import numpy as np
import cupy as cp
def generate_nd_compute_kernels(N):
    Module_CUDAC_MD = """
    extern "C" {
    
    __device__ float CompG(const float *ros, const float *mu,const float *gs,const int N_Comp) {
        float g_tmp = 0.0f;
        for (int k = 0; k < N_Comp; ++k) {
            g_tmp += ros[k] / mu[k];
        }
        float g = g_tmp;
        g_tmp = 0.0f;
        for (int k = 0; k < N_Comp; ++k) {
            g_tmp += ros[k] / mu[k] / (gs[k] - 1);
        }
        g = g / g_tmp + 1.0f;
        return g;
    }


    __global__ void ComputeLiqVar_MD(const float *conservative_variables, float *Uc, const float *gs,const float *mu, const int N_Comp,const int *NC,const int *NL) {
        int i = blockIdx.x * blockDim.x + threadIdx.x; 
        int j = blockIdx.y * blockDim.y + threadIdx.y;

        if (i < *NC && j < *NL) {
            int idxU=i*(4 + N_Comp);
            int idxUc=j *  *NC + i ;
            float g=0.0f;
            if (j == 3 || j == 4 || j == 6) {
                g = CompG(&conservative_variables[idxU + 4], mu, gs, N_Comp);
            }
            float V2=0.0f;
            if (j == 3 || j == 4 || j == 5 || j == 6) {
                V2 = 0.5 * (powf(conservative_variables[idxU + 1], 2) + powf(conservative_variables[idxU + 2], 2));
            }
            if (j == 0) {
                Uc[idxUc] = conservative_variables[idxU];
            } else if (j == 1 || j == 2) {
                Uc[idxUc] = conservative_variables[idxU + j] / conservative_variables[idxU];

            } else if (j == 3) {
                float tmp = 0.0;
                for (int k = 0; k < N_Comp; k++) {
                    tmp += conservative_variables[idxU + 4 + k] / mu[k];
                }
                Uc[idxUc] = conservative_variables[idxU] * (g - 1.0f) / (8.3144626f * tmp) * (conservative_variables[idxU + 3] * conservative_variables[idxU] - V2) / powf(conservative_variables[idxU], 2);
            } else if (j == 4) {
                Uc[idxUc] = (g - 1) * (conservative_variables[idxU + 3] * conservative_variables[idxU] - V2) / conservative_variables[idxU];
            } else if (j == 5) {
                Uc[idxUc] = sqrtf(2*V2)/conservative_variables[idxU];
            } else if (j == 6) {
                Uc[idxUc]=sqrtf(2.0f*V2/(g*(g-1.0f)*(conservative_variables[idxU+3]*conservative_variables[idxU]-V2)));
            } else {
                Uc[idxUc] = conservative_variables[idxU + j - 3] / conservative_variables[idxU];
            }
        }
    } 



    __global__ void AdjustDT_MD(float *dt, const float *Min_dt, const float *Max_dt, float *dt_real, float *Total_time_gpu) {
        if (threadIdx.x == 0) {

            if (isnan(*dt)) {
                *dt = 1000.0f;
            }

            if (*Min_dt > 0) {
                *dt = max(*dt, *Min_dt);
            }
            if (*Max_dt > 0) {
                *dt = min(*dt, *Max_dt);
            }

            *dt_real = *dt;
            *Total_time_gpu = *Total_time_gpu+*dt_real;
        }
    }

    __global__ void ComputeRes_MD(float *Res, const float *U1, const float *U2, const float *dts, const float *dt, const int *PseudoTime,const int *NC,const int N_Comp) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < *NC) {
            float Dt;
            if (*PseudoTime==1) {
                Dt = dts[i];
            } else {
                Dt = *dt;
            }
            Res[0 * *NC + i] = fabsf(U1[0 + i*(4+N_Comp)] - U2[0 + i*(4+N_Comp)]) / Dt;
            Res[1 * *NC + i] = fabsf(U1[1 + i*(4+N_Comp)] - U2[1 + i*(4+N_Comp)]) / Dt;
            Res[2 * *NC + i] = fabsf(U1[2 + i*(4+N_Comp)] - U2[2 + i*(4+N_Comp)]) / Dt;
            Res[3 * *NC + i] = fabsf(U1[3 + i*(4+N_Comp)] - U2[3 + i*(4+N_Comp)]) / Dt;
        }
    }

    __global__ void ComputeTimeStep_MD(const float *conservative_variables, const float *H, float *dts, const float *CFL, const float *gs, const float *mu,const int *NC,const int N_Comp) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < *NC) {
            float V = (powf(conservative_variables[i * (4+N_Comp) + 1], 2) + powf(conservative_variables[i * (4+N_Comp) + 2], 2)) / powf(conservative_variables[i * (4+N_Comp)], 2);
            float g = CompG(&conservative_variables[i*(4+N_Comp)+4],mu,gs,N_Comp);
            float c = sqrtf(g * (g - 1.0f) * (conservative_variables[i * (4+N_Comp) + 3] / conservative_variables[i * (4+N_Comp)] - 0.5f * V));
            dts[i] = *CFL * H[i] / (sqrtf(V) + c);
        }
    }

    __global__ void UpdateU_MD(float *U_new, const float *conservative_variables, const float *J_Face, const float *dts, const float *dt, const int *PseudoTime, const float a, const float b, const float c, const int *face_from_cell, const float *normals_signs, const float *face_lengths, const float *cell_areas, const int NC, const int N_Comp) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < NC) {
            int Size =4+N_Comp;
            int cfind =i * 3;
            int f0 = face_from_cell[cfind]; 
            int f1 = face_from_cell[cfind + 1];
            int f2 = face_from_cell[cfind + 2];

            float n0 = normals_signs[cfind];
            float n1 = normals_signs[cfind + 1];
            float n2 = normals_signs[cfind + 2];


            n0=n0*face_lengths[f0];

            n1=n1*face_lengths[f1];

            n2=n2*face_lengths[f2];

            float Dt = *PseudoTime==1 ? dts[i] : *dt;
            float k = -c * Dt / cell_areas[i];

            for (int j = 0; j < Size; j++) {
                U_new[i * Size + j] = a*conservative_variables[i * Size + j] + b*U_new[i * Size + j]+ k * (J_Face[f0 * Size + j] * n0 + J_Face[f1 * Size + j] * n1 + J_Face[f2 * Size + j] * n2);
            }
            float tmp=0.0f;
            for (int j = 4; j < Size; j++) {
                tmp=tmp+U_new[i * Size + j];
            }
            U_new[i * Size]=tmp;

        }
    }


    __device__ void D_MD(float* C, const float* Uj, const float* conservative_variables, float nx, float ny, float vl, float vnl,const float *mus,const float *gs,const int N_Comp,const float sgn,const float g) {
        float g_1=g-1.0f;
        float roU=conservative_variables[0];
        float roUj=Uj[0];

        float r=sqrtf(Uj[0]/conservative_variables[0]);
        float ro=r*conservative_variables[0];
        float u=(r*Uj[1]/Uj[0]+conservative_variables[1]/conservative_variables[0])/(r+1.0f);
        float v=(r*Uj[2]/Uj[0]+conservative_variables[2]/conservative_variables[0])/(r+1.0f);
        float V=0.5f*(u*u+v*v);
        float h=(r*(Uj[3]/Uj[0]+g_1*(Uj[3]*Uj[0]-0.5f*(Uj[1]*Uj[1]+Uj[2]*Uj[2]))/(Uj[0]*Uj[0]))+
                     (conservative_variables[3]/conservative_variables[0]+g_1*(conservative_variables[3]*conservative_variables[0]-0.5f*(conservative_variables[1]*conservative_variables[1]+conservative_variables[2]*conservative_variables[2]))/(conservative_variables[0]*conservative_variables[0])))/(r+1.0f);
        float Vn=nx*u+ny*v;
        float c=sqrtf(g_1*(h-V));
        V=g_1*V;
        float psi=0;
        for (int j = 0; j < N_Comp; j++) {
            psi=psi+conservative_variables[4+j]/mus[j];
        }
        psi=conservative_variables[0]*c*c/((g_1+1.0f)*psi);
        float Spsid=0;
        for (int j = 0; j < N_Comp; j++) {
            Spsid+=(Uj[4+j]-conservative_variables[4+j])*(1.0f-g_1/(gs[j]-1.0f))/mus[j];
        }
        Spsid=psi*Spsid;
        float l1=(V-c*Vn)*(Uj[0]-conservative_variables[0])-(g_1*u-c*nx)*(Uj[1]-conservative_variables[1])-(g_1*v-c*ny)*(Uj[2]-conservative_variables[2])+g_1*(Uj[3]-conservative_variables[3])+Spsid;
        float l2=(V+c*Vn)*(Uj[0]-conservative_variables[0])-(g_1*u+c*nx)*(Uj[1]-conservative_variables[1])-(g_1*v+c*ny)*(Uj[2]-conservative_variables[2])+g_1*(Uj[3]-conservative_variables[3])+Spsid;
        float SpR=fabs(Vn)+c;
        float L1=max(fabs(Vn),vl*SpR);
        float L3=max(fabs(Vn+c),vnl*SpR);
        float L4=max(fabs(Vn-c),vnl*SpR);
        C[1]=C[1]-(0.5f*L1*(Uj[1]-conservative_variables[1])+0.25f/(c*c)*(L3-L1)*l1*(u+c*nx)+0.25f/(c*c)*(L4-L1)*l2*(u-c*nx))*sgn;
        C[2]=C[2]-(0.5f*L1*(Uj[2]-conservative_variables[2])+0.25f/(c*c)*(L3-L1)*l1*(v+c*ny)+0.25f/(c*c)*(L4-L1)*l2*(v-c*ny))*sgn;
        C[3]=C[3]-(0.5f*L1*(Uj[3]-conservative_variables[3])+0.25f/(c*c)*(L3-L1)*l1*(h+c*Vn)+0.25f/(c*c)*(L4-L1)*l2*(h-c*Vn))*sgn;
        float tmp= 0.0f;
        for (int i = 0; i < N_Comp; i++) {
            tmp=(0.5f*L1*(Uj[4+i]-conservative_variables[4+i])+0.25f/(c*c)*(L3-L1)*l1*(conservative_variables[i+4]/conservative_variables[0])+0.25f/(c*c)*(L4-L1)*l2*(conservative_variables[i+4]/conservative_variables[0]))*sgn;
            C[4+i]=C[4+i]-tmp;
            C[0]=C[0]-tmp;
        }
    }

    __device__ void FG_MD(const float* conservative_variables,const float *mus,const float *gs,const int N_Comp,const float nx,const float ny, float* C,const float g) {
        float p=(g-1.0f)*(conservative_variables[3] * conservative_variables[0] - 0.5f * (conservative_variables[1] * conservative_variables[1] + conservative_variables[2] * conservative_variables[2])) / conservative_variables[0];
        C[0]=C[0]+conservative_variables[1]*nx+conservative_variables[2]*ny;
        C[1]=C[1]+(conservative_variables[1]*conservative_variables[1]/conservative_variables[0]+p)*nx+(conservative_variables[1]*conservative_variables[2]/conservative_variables[0])*ny;
        C[2]=C[2]+(conservative_variables[1]*conservative_variables[2]/conservative_variables[0])*nx+(conservative_variables[2]*conservative_variables[2]/conservative_variables[0]+p)*ny;
        C[3]=C[3]+(conservative_variables[1]*(conservative_variables[3]+p)/conservative_variables[0])*nx+(conservative_variables[2]*(conservative_variables[3]+p)/conservative_variables[0])*ny;
        for (int i = 4; i < 4+N_Comp; i++) {
            C[i]=C[i]+(conservative_variables[i]*conservative_variables[1]/conservative_variables[0])*nx+(conservative_variables[i]*conservative_variables[2]/conservative_variables[0])*ny;
        }
    }


    __device__ void Fn_MD(int cell, int n, float* J_Face, const float* conservative_variables, const float* Un, const float* Bounds, float nx, float ny,const float *gs,const float *mus, const int N_Comp) {
        float C[""" + str(N + 4) + """];
        for (int i = 0; i < 4+N_Comp; i++) {
            C[i]=0.0f;
        }
        float g=CompG(&conservative_variables[4],mus,gs,N_Comp);
        if (n != cell) {
            FG_MD(conservative_variables,mus,gs,N_Comp,nx,ny,C,g);
            FG_MD(Un,mus,gs,N_Comp,nx,ny,C,CompG(&Un[4],mus,gs,N_Comp));
            for (int i = 0; i < 4+N_Comp; i++) {
                C[i]=C[i]*0.5f;
            }
            D_MD(C,Un,conservative_variables,nx,ny,0.1f,0.2f,mus,gs,N_Comp,1.0f,g);
        } else {
            if (Bounds[0] == 0) {
                float p = (g - 1.0f) * (conservative_variables[3] * conservative_variables[0] - 0.5f * (conservative_variables[1] * conservative_variables[1] + conservative_variables[2] * conservative_variables[2])) / conservative_variables[0];
                C[1]=nx * p;
                C[2]=ny * p;
            } else if (Bounds[0] == 1) {
                float bnds[""" + str(13 + 3 * N) + """];
                for (int i = 0; i < 13+3*N_Comp; i++) {
                    bnds[i]=Bounds[i];
                }
                FG_MD(conservative_variables,mus,gs,N_Comp,nx,ny,C,g);
                for (int i = 0; i < 4+N_Comp; i++) {
                    C[i]=(C[i]+nx*bnds[5+N_Comp+i]+ny*bnds[9+N_Comp*2+i])*0.5f;
                }
                D_MD(C,&bnds[1],conservative_variables,nx,ny,0.0f,0.0f,mus,gs,N_Comp,-1.0f,g);
            }
        }
        for (int i = 0; i < 4+N_Comp; i++) {
            J_Face[i]=C[i];
        }
    }

    __global__ void LoopFaces_MD(float* J_Face, const float* conservative_variables,const int* face_from_cell, const int* BoundsMap, const float* Bounds, const int* boundary_face_from_face, const int* boundary_faces, const float2 *normals, const int2 *cell_from_face, const float *gs, const float *mus, const int NF,const int N_Comp) {
        int face = blockIdx.x * blockDim.x + threadIdx.x;
        __shared__ float g[""" + str(N) + """];
        __shared__ float mu[""" + str(N) + """];
        //__shared__ float Us[""" + str((N + 4) * 512) + """];
        __shared__ float Uns[""" + str((N + 4) * 512) + """];
        if (threadIdx.x<N_Comp){
            g[threadIdx.x]=gs[threadIdx.x];
            mu[threadIdx.x]=mus[threadIdx.x];
        }
        __syncthreads();
        if (face < NF) {
            int Size=4+N_Comp;
            int Bfff=boundary_face_from_face[face]; 
            float2 norm = normals[face];
            int2 cff = cell_from_face[face];
            float nx = norm.x;
            float ny = norm.y;
            int cell = cff.x;
            int n = cff.y;
            float u[""" + str(4 + N) + """];
            for (int i = 0; i < Size; i++) {
                u[i]=conservative_variables[cell * Size+i];
            }
            //float un[""" + str(4 + N) + """];
            //for (int i = 0; i < Size; i++) {
            //    un[i]=conservative_variables[n * Size+i];
            //}
            for (int i = 0; i < Size; i++) {
                Uns[threadIdx.x*Size+i]=conservative_variables[n * Size+i];
            }
            //for (int i = 0; i < Size; i++) {
            //    Us[threadIdx.x*Size+i]=conservative_variables[cell * Size+i];
            //}
            int b = (cell == n) ? BoundsMap[Bfff] : 0;
            Fn_MD(cell, n, &J_Face[face * Size], u, &Uns[threadIdx.x*Size], &Bounds[b * (13+N_Comp*3)], nx, ny, g,mu,N_Comp);
        }
    }
    }
    """
    return Module_CUDAC_MD

def create_nd_bounds_generator(BC, g, mu):
    N_Comp = int(len(BC[0]) - 4)
    N_Comp_3 = 3 + N_Comp
    lbc = 13 + 3 * N_Comp
    devFuncs = ""
    devFuncsTable = ""
    Types = ""
    NB = len(BC)
    for i in range(len(BC)):
        Types += str(np.float32(int(BC[i][0]))) + "f,"
        for j in range(N_Comp_3):
            devFuncs += "__device__ float func" + str(i * (N_Comp_3) + j) + "(float t) { return " + str(
                BC[i][j + 1]) + "; }\n"
            devFuncsTable += f"func{i * (N_Comp_3) + j},"

    devFuncsTable = devFuncsTable[:-1]
    Types = Types[:-1]
    gs = ""
    mus = ""
    for i in range(N_Comp):
        gs += str(np.float32(g[i])) + "f,"
        mus += str(np.float32(mu[i])) + "f,"
    gs = gs[:-1]
    mus = mus[:-1]
    Module_CUDAC = '\nextern "C" {\n'
    Module_CUDAC += devFuncs
    Module_CUDAC += "typedef float(*devFunc)(float t);\n"
    Module_CUDAC += "__device__ devFunc funcTable[] = { " + devFuncsTable + " };\n"
    Module_CUDAC += "__device__ float Types[] = { " + Types + " };\n"
    Module_CUDAC += "__device__ float gs[] = { " + gs + " };\n"
    Module_CUDAC += "__device__ float mus[] = { " + mus + " };\n"
    ros_ = "float ros_[" + str(N_Comp) + "]={"
    for i in range(N_Comp):
        ros_ += "funcTable[i*" + str(N_Comp_3) + "+" + str(i) + "](*t),"
    ros_ = ros_[:-1] + "};\n"
    ros_ += "			float u_=funcTable[i*" + str(N_Comp_3) + "+" + str(N_Comp) + "](*t);\n"
    ros_ += "			float v_=funcTable[i*" + str(N_Comp_3) + "+" + str(N_Comp + 1) + "](*t);\n"
    ros_ += "			float p_=funcTable[i*" + str(N_Comp_3) + "+" + str(N_Comp + 2) + "](*t);\n"
    Module_CUDAC += """__device__ float CompG(const float *ros, const float *mu,const float *gs) {
        float g_tmp = 0.0f;
        for (int k = 0; k < """ + str(N_Comp) + """; ++k) {
            g_tmp += ros[k] / mu[k];
        }
        float g = g_tmp;
        g_tmp = 0.0f;
        for (int k = 0; k < """ + str(N_Comp) + """; ++k) {
            g_tmp += ros[k] / mu[k] / (gs[k] - 1);
        }
        g = g / g_tmp + 1.0f;
        return g;
    }
    """
    Module_CUDAC += """__global__ void CreateBoundsCUDA(const float *t,float *Bounds) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i<""" + str(NB) + """){
            """ + ros_ + """
            float g_=CompG(ros_, mus,gs);
            float ro_=0.0f;
            for (int j=0; j<""" + str(N_Comp) + """; j++){
                ro_=ro_+ros_[j];
            }
            float E_=p_/(g_-1.0f)/ro_+0.5f*(u_*u_+v_*v_);

            Bounds[i*""" + str(lbc) + """]=Types[i];
            Bounds[i*""" + str(lbc) + """+1]=ro_;
            Bounds[i*""" + str(lbc) + """+2]=ro_*u_;
            Bounds[i*""" + str(lbc) + """+3]=ro_*v_;
            Bounds[i*""" + str(lbc) + """+4]=ro_*E_;
            for (int j=0; j<""" + str(N_Comp) + """; j++){
                Bounds[i*""" + str(lbc) + """+5+j]=ros_[j];
            }
            Bounds[i*""" + str(lbc) + """+""" + str(5 + N_Comp) + """]=ro_*u_;
            Bounds[i*""" + str(lbc) + """+""" + str(6 + N_Comp) + """]=u_*u_*ro_+p_;
            Bounds[i*""" + str(lbc) + """+""" + str(7 + N_Comp) + """]=ro_*u_*v_;
            Bounds[i*""" + str(lbc) + """+""" + str(8 + N_Comp) + """]=ro_*u_*(E_+p_/ro_);
            for (int j=0; j<""" + str(N_Comp) + """; j++){
                Bounds[i*""" + str(lbc) + """+""" + str(9 + N_Comp) + """+j]=ros_[j]*u_;
            }
            Bounds[i*""" + str(lbc) + """+""" + str(9 + 2 * N_Comp) + """]=ro_*v_;
            Bounds[i*""" + str(lbc) + """+""" + str(10 + 2 * N_Comp) + """]=ro_*u_*v_;
            Bounds[i*""" + str(lbc) + """+""" + str(11 + 2 * N_Comp) + """]=v_*v_*ro_+p_;
            Bounds[i*""" + str(lbc) + """+""" + str(12 + 2 * N_Comp) + """]=ro_*v_*(E_+p_/ro_);
            for (int j=0; j<""" + str(N_Comp) + """; j++){
                Bounds[i*""" + str(lbc) + """+""" + str(13 + 2 * N_Comp) + """+j]=ros_[j]*v_;
            }
        }
    }
    }
    """
    # print(Module_CUDAC)
    module = cp.RawModule(code=Module_CUDAC)
    CreateBoundsCUDA = module.get_function('CreateBoundsCUDA')
    return CreateBoundsCUDA