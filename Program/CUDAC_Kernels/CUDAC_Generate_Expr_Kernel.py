import cupy as cp
def create_cuda_expression_kernel(Expr, BoundFacesGroups, ViscFlow, modified_visc_stress_tensor, mu1, mu2, l_heat):
    if not (ViscFlow):
        devFuncs = ""
        devFuncsTable = ""
        NE = len(Expr)
        indxs = []
        strides = [0]
        for i in range(0, len(BoundFacesGroups)):
            strides.append(strides[-1] + len(BoundFacesGroups[i]))
        for i in range(NE):
            ex = Expr[i][1]
            devFuncs += "__device__ float func" + str(
                i) + "(float T,float P,float ro,float u,float v,float E,float2 n,float l) { return " + str(ex) + "; }\n"
            devFuncsTable += f"func{i},"
            indxs.append(Expr[i][0])
        devFuncsTable = devFuncsTable[:-1]
        Module_CUDAC = '\nextern "C" {\n'
        Module_CUDAC += devFuncs
        Module_CUDAC += "typedef float(*devFunc)(float T,float P,float ro,float u,float v,float E,float2 n,float l);\n"
        Module_CUDAC += "__device__ devFunc expr[] = { " + devFuncsTable + " };\n"
        Module_CUDAC += "__device__ int indxs[] = { " + str(indxs)[1:-1] + " };\n"
        Module_CUDAC += "__device__ int strides[] = { " + str(strides)[1:-1] + " };\n"

        Module_CUDAC += """__global__ void ExprCUDA(const float ref_T,const float ref_c,const float ref_ro,const float g,const float *Lens,const float2 *normals,const float4 *conservative_variables,const int2 *cell_from_face,const int *BFG, float *res) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i<""" + str(NE) + """){
                int idx=indxs[i];
                int b=strides[idx];
                int e=strides[idx+1];
                float r=0.0f;
                for (int k = b; k < e; ++k) {
                    int face=BFG[k];
                    int2 cells=cell_from_face[face];
                    float4 uc=conservative_variables[cells.x];
                    float vel = 0.5 * (uc.y*uc.y + uc.z*uc.z);
                    float tmp = g * (g - 1) * (uc.w * uc.x - vel);
                    float T=tmp / (uc.x*uc.x) * ref_T;
                    float P=tmp/(g*uc.x) * ref_c*ref_c* ref_ro;
                    float ro=uc.x*ref_ro;
                    float u=uc.y/uc.x*ref_c;
                    float v=uc.z/uc.x*ref_c;
                    float E=uc.w/uc.x*ref_c*ref_c*ref_c;
                    float2 n=normals[face];
                    float l=Lens[face];
                    r+=expr[i](T,P,ro,u,v,E,n,l);
                }
                res[i]=r;
            }
        }
        }
        """
        # print(Module_CUDAC)
        module = cp.RawModule(code=Module_CUDAC)
        ExprCUDA = module.get_function('ExprCUDA')
    else:
        devFuncs = ""
        devFuncsTable = ""
        NE = len(Expr)
        indxs = []
        strides = [0]
        for i in range(0, len(BoundFacesGroups)):
            strides.append(strides[-1] + len(BoundFacesGroups[i]))
        for i in range(NE):
            ex = Expr[i][1]
            devFuncs += "__device__ float func" + str(
                i) + "(float T,float P,float ro,float u,float v,float E,float2 n,float l,float2 gradU,float2 gradV,float2 gradT,float2 Tn,float mu_visc, float l_heat, float2 Tx, float2 Ty) { return " + str(
                ex) + "; }\n"
            devFuncsTable += f"func{i},"
            indxs.append(Expr[i][0])
        devFuncsTable = devFuncsTable[:-1]
        Module_CUDAC = """
        extern "C" {
        __device__ float Compute_mu(const float T,const float ro) {
            return """ + str(mu1) + """;
        }
        __device__ float Compute_mu_bulk(const float T,const float ro) {
            return """ + str(mu2) + """;
        }
        __device__ float Compute_l_heat(const float T,const float ro) {
            return """ + str(l_heat) + """;
        }

        """
        Module_CUDAC += devFuncs
        Module_CUDAC += "typedef float(*devFunc)(float T,float P,float ro,float u,float v,float E,float2 n,float l,float2 gradU,float2 gradV,float2 gradT,float2 Tn,float mu_visc, float l_heat, float2 Tx, float2 Ty);\n"
        Module_CUDAC += "__device__ devFunc expr[] = { " + devFuncsTable + " };\n"
        Module_CUDAC += "__device__ int indxs[] = { " + str(indxs)[1:-1] + " };\n"
        Module_CUDAC += "__device__ int strides[] = { " + str(strides)[1:-1] + " };\n"

        Module_CUDAC += """__global__ void ExprCUDA(const float ref_T,const float ref_c,const float ref_ro,const float g,const float *Lens,const float2 *normals,const float4 *conservative_variables,const int2 *cell_from_face,const int *BFG, float *res,float2 *gradU,float2 *gradV,float2 *gradT) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i<""" + str(NE) + """){
                int idx=indxs[i];
                int b=strides[idx];
                int e=strides[idx+1];
                float r=0.0f;
                for (int k = b; k < e; ++k) {
                    int face=BFG[k];
                    int2 cells=cell_from_face[face];
                    float4 uc=conservative_variables[cells.x];
                    float vel = 0.5 * (uc.y*uc.y + uc.z*uc.z);
                    float tmp = g * (g - 1) * (uc.w * uc.x - vel);
                    float T=tmp / (uc.x*uc.x) * ref_T;
                    float P=tmp/(g*uc.x) * ref_c*ref_c* ref_ro;
                    float ro=uc.x*ref_ro;
                    float u=uc.y/uc.x*ref_c;
                    float v=uc.z/uc.x*ref_c;
                    float E=uc.w/uc.x*ref_c*ref_c*ref_c;
                    float2 gU=gradU[cells.x];
                    float2 gV=gradV[cells.x];
                    float2 gT=gradT[cells.x];
                    gU.x*=ref_c;
                    gU.y*=ref_c;
                    gV.x*=ref_c;
                    gV.y*=ref_c;
                    gT.x*=ref_T;
                    gT.y*=ref_T;
                    float2 n=normals[face];
                    float l=Lens[face];
                    float mu_visc=Compute_mu(T,ro);
                    float mu_visc_bulk=Compute_mu_bulk(T,ro);
                    float l_heat=Compute_l_heat(T,ro);
                    float2 Tn;
                    float2 Tx;
                    float2 Ty;
                    """
        if modified_visc_stress_tensor:
            Module_CUDAC +="""
                    Tx.x=mu_visc*(gU.x-gV.y)+mu_visc_bulk*(gU.x+gV.y);
                    Ty.y=mu_visc*(gV.y-gU.x)+mu_visc_bulk*(gU.x+gV.y);
                    """
        else:
            Module_CUDAC += """
                    Tx.x=2*mu_visc*(2*gU.x-gV.y)/3+mu_visc_bulk*(gU.x+gV.y);
                    Ty.y=2*mu_visc*(2*gV.y-gU.x)/3+mu_visc_bulk*(gU.x+gV.y);
                    """
        Module_CUDAC +="""
                    Tx.y=mu_visc*(gU.y+gV.x);
                    Ty.x=Tx.y;
                    Tn.x=Tx.x*n.x+Tx.y*n.y;
                    Tn.y=Ty.x*n.x+Ty.y*n.y;
                    r+=expr[i](T,P,ro,u,v,E,n,l,gU,gV,gT,Tn,mu_visc,l_heat,Tx,Ty);
                }
                res[i]=r;
            }
        }
        }
        """
        # print(Module_CUDAC)
        module = cp.RawModule(code=Module_CUDAC)
        ExprCUDA = module.get_function('ExprCUDA')
    return ExprCUDA