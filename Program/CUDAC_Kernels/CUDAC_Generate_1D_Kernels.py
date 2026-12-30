import numpy as np
import cupy as cp
def generate_1d_compute_kernels(MixedMesh, ViscFlow,modified_visc_stress_tensor, mu1, mu2, l_heat, T_ref, ro_ref, EntrFix, SolvType, vl=0, vnl=0, GodunovPIter=25, GodunovPTOL=1e-6, VacuumResolver=True, LM=False, LM_M0=0.05):
    Module_CUDAC_All = """
    extern "C" {
    
    __global__ void AdjustDT(float *dt, const float Min_dt, const float Max_dt, const float ref_c, float *dt_real, float *Total_time_gpu) {
        if (threadIdx.x == 0) {
            float locdt=*dt;
            if (isnan(locdt)) {
                locdt = 10000.0f;
            }
    
            if (Min_dt > 0) {
                locdt = max(locdt, Min_dt);
            }
            if (Max_dt > 0) {
                locdt = min(locdt, Max_dt);
            }
    
            *dt=locdt;
            *dt_real = locdt / ref_c;
            *Total_time_gpu = *Total_time_gpu+*dt_real;
        }
    }
    
    __global__ void ComputeRes(float *Res, const float4 *U1, const float4 *U2, const float *dts, const float *dt, const int PseudoTime,const int NC) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < NC) {
            float dt_loc=*dt;
            float4 u1=U1[i];
            float4 u2=U2[i];
            float Dt;
            if (PseudoTime==1) {
                Dt = dts[i];
            } else {
                Dt = dt_loc;
            }
            Res[i] = fabsf(u1.x - u2.x) / Dt;
            Res[1 * NC + i] = fabsf(u1.y - u2.y) / Dt;
            Res[2 * NC + i] = fabsf(u1.z - u2.z) / Dt;
            Res[3 * NC + i] = fabsf(u1.w - u2.w) / Dt;
        }
    }
    
    
    __global__ void ComputeTimeStep(const float4 *conservative_variables, const float *H, float *dts, const float CFL, const float g,const int NC) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < NC) {
            float4 Ui=conservative_variables[i];
            float h=H[i];
            float V =fmaf(Ui.z, Ui.z, Ui.y*Ui.y)/(Ui.x*Ui.x);
            float c = sqrtf(g * (g - 1.0f) * (Ui.w / Ui.x - 0.5f * V));
            dts[i] = CFL * h / (sqrtf(V) + c);
        }
    }
    """
    if ViscFlow:
        Module_CUDAC_All += """
        __device__ float Compute_mu(const float T,const float ro) {
            return """ + str(mu1).replace("T", "(T*" + str(T_ref) + ")").replace("ro", "(ro*" + str(ro_ref) + ")") + """;
        }
        __device__ float Compute_mu_bulk(const float T,const float ro) {
            return """ + str(mu2).replace("T", "(T*" + str(T_ref) + ")").replace("ro", "(ro*" + str(ro_ref) + ")") + """;
        }
        __device__ float Compute_l_heat(const float T,const float ro) {
            return """ + str(l_heat).replace("T", "(T*" + str(T_ref) + ")").replace("ro", "(ro*" + str(ro_ref) + ")") + """;
        }

        """
    Module_CUDAC_All += """
    __device__ float Compute_P(const float4 conservative_variables,const float g) {
        return (g - 1.0f) * (conservative_variables.w * conservative_variables.x - 0.5f * (conservative_variables.y * conservative_variables.y + conservative_variables.z * conservative_variables.z)) / conservative_variables.x;
    }
    __device__ float Compute_T(const float4 conservative_variables,const float g) {
        return g * (g - 1.0f) * (conservative_variables.w * conservative_variables.x - 0.5f * (conservative_variables.y*conservative_variables.y + conservative_variables.z*conservative_variables.z)) / (conservative_variables.x*conservative_variables.x); //* ref_T
    }"""
    Module_CUDAC_All += """
    __global__ void ComputeLiqVar(const float4 *conservative_variables, float *Uc, const float g, const float ref_ro, const float ref_c, const float ref_T, const int NC, const int NL,const float *Res""" + (
        ",const float *gradU,const float *gradV,const float *gradT" if ViscFlow else "") + """) {
        int i = blockIdx.x * blockDim.x + threadIdx.x; 

        if (i < NC) {
            float4 u=conservative_variables[i];
            Uc[i] = u.x * ref_ro; //ro
            Uc[(NC + i)] = u.y / u.x * ref_c; //u
            Uc[(2 * NC + i)] = u.z / u.x * ref_c; //v
            float vel = 0.5 * (u.y*u.y + u.z*u.z);
            float tmp = g * (g - 1) * (u.w * u.x - vel);
            Uc[(3 * NC + i) ] = tmp / (u.x*u.x) * ref_T; //T
            Uc[(4 * NC + i) ] = tmp/(g*u.x) * ref_c*ref_c* ref_ro; //P
            Uc[(5 * NC + i) ] = sqrtf(2*vel) / u.x * ref_c; //Vabs
            Uc[(6 * NC + i) ] = sqrtf(2*vel) / sqrtf(tmp); //M
            Uc[(7 * NC + i) ] = Res[i]* ref_ro; //res_ro
            Uc[(8 * NC + i) ] = Res[NC+i]* ref_c* ref_ro; //res_rou
            Uc[(9 * NC + i) ] = Res[2*NC+i]* ref_c* ref_ro; //res_rov
            Uc[(10 * NC + i) ] = Res[3*NC+i]* ref_c* ref_c*ref_c* ref_ro; //res_roE
            Uc[(11 * NC + i) ] = logf(tmp / (u.x*u.x))-(g-1.0f)/g*logf(tmp/u.x); //ds """
    if ViscFlow:
        Module_CUDAC_All += """
                Uc[(12 * NC + i) ] = sqrtf(gradU[i*2]*gradU[i*2]+gradU[i*2+1]*gradU[i*2+1])* ref_c; //grad_u 
                Uc[(13 * NC + i) ] = sqrtf(gradV[i*2]*gradV[i*2]+gradV[i*2+1]*gradV[i*2+1])* ref_c; //grad_v
                Uc[(14 * NC + i) ] = sqrtf(gradT[i*2]*gradT[i*2]+gradT[i*2+1]*gradT[i*2+1])* ref_T; //grad_T
                Uc[(15 * NC + i) ] = ref_c*ref_c*(-0.5f*(gradU[i*2]*gradU[i*2]+gradV[i*2+1]*gradV[i*2+1])-gradU[i*2+1]*gradV[i*2]);// Q-cr
                Uc[(16 * NC + i) ] = ref_c*(gradV[i*2]-gradU[i*2+1]); //w_z"""
    Module_CUDAC_All += """
        }
    } """

    if ViscFlow:
        Module_CUDAC_All += """
        __device__ float2 ComputeFaceGrad(const float2 r,const float l,const float2 fgrad1,const float2 fgrad2,const float f1,const float f2,const int M) {
        	if (M==0){
                float2 meanGrad;
            	meanGrad.x=(fgrad1.x+fgrad2.x)*0.5f; 
            	meanGrad.y=(fgrad1.y+fgrad2.y)*0.5f; 
            	float DirDer=(f2-f1)/l;
            	float2 appGrad;
                appGrad.x=meanGrad.x-(meanGrad.x*r.x+meanGrad.y*r.y-DirDer*l)*r.x/(l*l);
                appGrad.y=meanGrad.y-(meanGrad.x*r.x+meanGrad.y*r.y-DirDer*l)*r.y/(l*l);
            	return appGrad;
                //return meanGrad;
            } else {
                return fgrad2;
            }
        }
        __device__ void ViscFlux(const float nx,const float ny,const float g,const float2 r,const float l,const float4 conservative_variables,const float4 Un,const float2 gradU,const float2 gradUn,const float2 gradV,const float2 gradVn,const float2 gradT,const float2 gradTn,float4 *C,const float sgn,const int M){
            float2 appGradU=ComputeFaceGrad(r,l,gradU,gradUn,conservative_variables.y/conservative_variables.x,Un.y/Un.x,M);
            float2 appGradV=ComputeFaceGrad(r,l,gradV,gradVn,conservative_variables.z/conservative_variables.x,Un.z/Un.x,M);
            float T=g * (g - 1.0f) * (conservative_variables.w * conservative_variables.x - 0.5f * (conservative_variables.y*conservative_variables.y + conservative_variables.z*conservative_variables.z)) / (conservative_variables.x*conservative_variables.x);
            float Tn=g * (g - 1.0f) * (Un.w * Un.x - 0.5f * (Un.y*Un.y + Un.z*Un.z)) / (Un.x*Un.x);
            float2 appGradT=ComputeFaceGrad(r,l,gradT,gradTn,T,Tn,M);

            float mu_visc=Compute_mu((T+Tn)*0.5f,(conservative_variables.x+Un.x)/2);
            float mu_visc_bulk=Compute_mu_bulk((T+Tn)*0.5f,(conservative_variables.x+Un.x)/2);
            float l_heat=Compute_l_heat((T+Tn)*0.5f,(conservative_variables.x+Un.x)/2);
            // usually t_ij=mu*(dv_i/dx_k+dv_k/dx_i-2/3*delta_ik*div(v))+mu_bulk*delta_ik*div(v), 
            //but what if t_ij=mu*(dv_i/dx_k+dv_k/dx_i-2/n*delta_ik*div(v))+mu_bulk*delta_ik*div(v), where n=num of dim
            //that can bring back tr(t)=0 for 2D when mu_bulk=0
            //is that legit? idk
            """
        if modified_visc_stress_tensor:
            Module_CUDAC_All += """
            float txx=mu_visc*(appGradU.x-appGradV.y)+mu_visc_bulk*(appGradU.x+appGradV.y); 
            float tyy=mu_visc*(appGradV.y-appGradU.x)+mu_visc_bulk*(appGradU.x+appGradV.y);
            """
        else:
            Module_CUDAC_All += """
            float txx=2*mu_visc*(2*appGradU.x-appGradV.y)/3+mu_visc_bulk*(appGradU.x+appGradV.y); 
            float tyy=2*mu_visc*(2*appGradV.y-appGradU.x)/3+mu_visc_bulk*(appGradU.x+appGradV.y);
            """
        Module_CUDAC_All += """
            float txy=mu_visc*(appGradV.x+appGradU.y);
            float qx=l_heat*appGradT.x;
            float qy=l_heat*appGradT.y;

            C->y+=(txx*nx+txy*ny)*sgn;
            C->z+=(txy*nx+tyy*ny)*sgn;
            //C->y=appGradU.y;
            C->w+=0.5f*sgn*(((conservative_variables.y/conservative_variables.x+Un.y/Un.x)*txx+(conservative_variables.z/conservative_variables.x+Un.z/Un.x)*txy+2*qx)*nx+((conservative_variables.y/conservative_variables.x+Un.y/Un.x)*txy+(conservative_variables.z/conservative_variables.x+Un.z/Un.x)*tyy+2*qy)*ny);//(qx*nx+qy*ny)*sgn;
        }"""

    if SolvType == "Exact Godunov":
        Module_CUDAC_All += """
        __device__ float fLR(const float p,const float g,const float pB,const float a,const float A,const float B){
            return (p>pB) ? (p-pB)*sqrtf(A/(p+B)) : 2.0f*a/(g-1.0f)*(__powf(p/pB,(g-1.0f)/(2.0f*g))-1.0f);
        }
        __device__ float fLR_der(const float p,const float g,const float ro,const float pB,const float a,const float A,const float B){
            return (p>pB) ? (1.0f-((p-pB)/(2.0f*(B+p))))*sqrtf(A/(p+B)) : 1.0f/(ro*a)*__powf(p/pB,-(g+1.0f)/(2.0f*g));
        }
        __device__ float f(const float p,const float g,const float du,const float pL,const float aL,const float AL,const float BL,const float pR,const float aR,const float AR,const float BR){
            return fLR(p,g,pR,aR,AR,BR)+fLR(p,g,pL,aL,AL,BL)+du;
        }
        __device__ float f_der(const float p,const float g,const float roL,const float pL,const float aL,const float AL,const float BL,const float roR,const float pR,const float aR,const float AR,const float BR){
            return fLR_der(p,g,roR,pR,aR,AR,BR)+fLR_der(p,g,roL,pL,aL,AL,BL);
        }
        __device__ void WRfan(const float g,const float aR,const float uR,const float roR,const float pR,float *ro_RP,float *u_RP,float *p_RP){
            float tmp=__powf(2.0f/(g+1.0f)-(g-1.0f)/(g+1.0f)/aR*(uR),2.0f/(g-1.0f));
            *ro_RP=roR*tmp;
            *u_RP=2.0f/(g+1.0f)*(-aR+0.5f*(g-1.0f)*uR);
            *p_RP=pR*__powf(tmp,g);
        }
        __device__ void WLfan(const float g,const float aL,const float uL,const float roL,const float pL,float *ro_RP,float *u_RP,float *p_RP){
            float tmp=__powf(2.0f/(g+1.0f)+(g-1.0f)/(g+1.0f)/aL*uL,2.0f/(g-1.0f));
            *ro_RP=roL*tmp;
            *u_RP=2.0f/(g+1.0f)*(aL+0.5f*(g-1.0f)*uL);
            *p_RP=pL*__powf(tmp,g);
        }
        __device__ void WL0(const float g,const float S_L,const float uR,const float roR,const float pR,const float aL,const float uL,const float roL,const float pL,float *ro_RP,float *u_RP,float *p_RP){
            if (0.0f<=uL-aL){ //WL
                *ro_RP=roL;
                *u_RP=uL;
                *p_RP=pL;
            } else {
                if (0.0f>=S_L){ //W0
                    *ro_RP=0.0f;
                    *u_RP=S_L;
                    *p_RP=0.0f;
                } else { //WLfan
                    WLfan(g,aL,uL,roL,pL,ro_RP,u_RP,p_RP);
                }
            }
        }
        __device__ void WR0(const float g,const float S_R,const float uL,const float roL,const float pL,const float aR,const float uR,const float roR,const float pR,float *ro_RP,float *u_RP,float *p_RP){
            if (0.0f>=uR+aR){ //WR
                *ro_RP=roR;
                *u_RP=uR;
                *p_RP=pR;
            } else {
                if (0.0f<=S_R){ //W0
                    *ro_RP=0.0f;
                    *u_RP=S_R;
                    *p_RP=0.0f;
                } else { //WRfan
                    WRfan(g,aR,uR,roR,pR,ro_RP,u_RP,p_RP);
                }
            }
        }
        __device__ float4 GodunovExactSolver(const float4 WR, const float4 WL,const float g) { //Toro, Riemann Solvers and Numerical Methods for Fluid Dynamics
            float TOL=""" + str(GodunovPTOL) + """;
            float pL=WL.w;
            float pR=WR.w;
            float roL=WL.x;
            float roR=WR.x;
            float uL=WL.y;
            float uR=WR.y;
            float vL=WL.z;
            float vR=WR.z;
            float du=uR-uL;
            float AL=2.0f/(roL*(g+1.0f));
            float AR=2.0f/(roR*(g+1.0f));
            float BL=(g-1.0f)/(g+1.0f)*pL;
            float BR=(g-1.0f)/(g+1.0f)*pR;
            float aL=sqrtf(g*pL/roL);
            float aR=sqrtf(g*pR/roR);

            float ro_RP=0.0f;
            float u_RP=0.0f;
            float v_RP=0.0f;
            float p_RP=0.0f;
            float tmp=0.0f;
            """
        if VacuumResolver:
            Module_CUDAC_All += """
                if (pR<=TOL and pL<=TOL){
                    return make_float4(0.0f,(uL+uR)*0.5f,(vL+vR)*0.5f,0.0f);
                }
                if (pR<=TOL and pL>TOL){ //right vacuum
                    float S_L=uL+2.0f*aL/(g-1.0f);
                    WL0(g,S_L,uR,roR,pR,aL,uL,roL,pL,&ro_RP,&u_RP,&p_RP);
                    v_RP= (0.0f<u_RP) ? vL : vR;
                    return make_float4(ro_RP,u_RP,v_RP,p_RP);
                }

                if (pL<=TOL and pR>TOL){ //left vacuum
                    float S_R=uR-2.0f*aR/(g-1.0f);
                    WR0(g,S_R,uL,roL,pL,aR,uR,roR,pR,&ro_RP,&u_RP,&p_RP);
                    v_RP= (0.0f<u_RP) ? vL : vR;
                    return make_float4(ro_RP,u_RP,v_RP,p_RP);
                }
                if (pL>TOL and pR>TOL and 0.9f*2.0f/(g-1.0f)*(aL+aR)<=uR-uL){
                    float S_L=uL+2.0f*aL/(g-1.0f);
                    float S_R=uR-2.0f*aR/(g-1.0f);
                    if (0.0f<=S_L){ // WL0
                        WL0(g,S_L,uR,roR,pR,aL,uL,roL,pL,&ro_RP,&u_RP,&p_RP);
                    } else{
                        if (0.0f>=S_R){ //WR0
                            WR0(g,S_R,uL,roL,pL,aR,uR,roR,pR,&ro_RP,&u_RP,&p_RP);
                        } else { //W0
                            ro_RP=0.0f; 
                            u_RP=(S_R+S_L)*0.5f; 
                            p_RP=0.0f;
                        }
                    }
                    v_RP= (0.0f<u_RP) ? vL : vR;
                    return make_float4(ro_RP,u_RP,v_RP,p_RP);
                }"""

        Module_CUDAC_All += """
            if(f(min(pR,pL),g,du,pL,aL,AL,BL,pR,aR,AR,BR)>0.0f and f(max(pR,pL),g,du,pL,aL,AL,BL,pR,aR,AR,BR)>0.0f){
                p_RP=__powf((aL+aR-0.5f*(g-1.0f)*(uR-uL))/(aL/__powf(pL,0.5f*(g-1.0f)/g)+aR/__powf(pR,0.5f*(g-1.0f)/g)),2.0f*g/(g-1.0f));
            } else {
                float p_PV=max(TOL,0.5f*(pL+pR)-0.125f*(uR-uL)*(roR+roL)*(aR+aL));
                float gL=sqrtf(AL/(p_PV+BL));
                float gR=sqrtf(AR/(p_PV+BR));
                p_RP=max(TOL,(gL*pL+gR*pR-du)/(gL+gR));
            }
            float new_p_RP=p_RP;
            float CHA=10000.0f;
            int j=0;
            while (CHA>TOL and j<""" + str(GodunovPIter) + """) {
                new_p_RP=p_RP-f(p_RP,g,du,pL,aL,AL,BL,pR,aR,AR,BR)/f_der(p_RP,g,roL,pL,aL,AL,BL,roR,pR,aR,AR,BR);
                CHA=2.0f*fabsf(new_p_RP-p_RP)/(new_p_RP+p_RP);
                p_RP=new_p_RP;
                j+=1;
            }

            if (p_RP<0.0f){ 
                p_RP=0.0f;
            }
            u_RP=(uL+uR+fLR(p_RP,g,pR,aR,AR,BR)-fLR(p_RP,g,pL,aL,AL,BL))*0.5f;
            v_RP= (0.0f<u_RP) ? vL : vR;
            int reverse=(0.0f<u_RP) ? 0 : 1;
            if (reverse==1){
                u_RP=-u_RP;
                tmp=uL;
                uL=-uR;
                uR=-tmp;
                tmp=roL;
                roL=roR;
                roR=tmp;
                tmp=pL;
                pL=pR;
                pR=tmp;
                tmp=aL;
                aL=aR;
                aR=tmp;
            }
            if (p_RP>pL){ //shock
                float cell_areas=uL-aL*sqrtf(0.5f*(g+1.0f)*p_RP/(pL*g)+0.5f*(g-1.0f)/g);
                if (0.0f<cell_areas){ //W=WL
                    ro_RP=roL;
                    u_RP=uL;
                    p_RP=pL;
                } else { //W=W*face_lengths
                    ro_RP=roL*((p_RP/pL+(g-1.0f)/(g+1.0f))/((g-1.0f)/(g+1.0f)*p_RP/pL+1.0f));
                }
            } else { //rarefaction
                float S_H=uL-aL;
                float S_T=u_RP-aL*__powf(p_RP/pL,0.5f*(g-1.0f)/g);
                if (0.0f<S_H){ //W=WL
                    ro_RP=roL;
                    u_RP=uL;
                    p_RP=pL;
                } else {
                    if (0.0f>S_T){ //W=W*face_lengths
                        tmp=__powf(2.0f/(g+1.0f)+(g-1.0f)/(g+1.0f)/aL*(uL-S_T),2.0f/(g-1.0f));
                        ro_RP=roL*tmp;
                    } else { //W=WLfan
                        WLfan(g,aL,uL,roL,pL,&ro_RP,&u_RP,&p_RP);
                    } 
                }
            }
            if (reverse==1){
                u_RP=-u_RP;
            }

            return make_float4(ro_RP,u_RP,v_RP,p_RP);
        }

        __device__ void GodunovExactFlux(const float4 UR, const float4 UL,const float g,const float nx,const float ny,float4 *C) {
            float4 WL=make_float4(UL.x,UL.y/UL.x,UL.z/UL.x,(g - 1.0f) * (UL.w - 0.5f * (UL.y * UL.y + UL.z * UL.z)/ UL.x));
            float4 WR=make_float4(UR.x,UR.y/UR.x,UR.z/UR.x,(g - 1.0f) * (UR.w - 0.5f * (UR.y * UR.y + UR.z * UR.z)/ UR.x));
            float Vn=WL.y*nx+WL.z*ny;
            float Vt=WL.y*ny-WL.z*nx;
            WL.y=Vn;
            WL.z=Vt;
            Vn=WR.y*nx+WR.z*ny;
            Vt=WR.y*ny-WR.z*nx;
            WR.y=Vn;
            WR.z=Vt;
            if (UL.x<=0.0f){
                WL=make_float4(0.0f,0.0f,0.0f,0.0f);
            }
            if (UR.x<=0.0f){
                WR=make_float4(0.0f,0.0f,0.0f,0.0f);
            }

            float4 res=GodunovExactSolver(WR,WL,g);

            float u=res.y*nx+res.z*ny;
            float v=res.y*ny-res.z*nx;

            C->x +=  res.x*res.y;
            C->y += (res.x*u*u + res.w)*nx+(res.x*u*v )*ny;
            C->z += (res.x*u*v)*nx+(res.x*v*v + res.w)*ny;
            C->w += u*(res.w*g/(g - 1.0f)+ 0.5f * (u*u + v*v)*res.x)*nx+v*(res.w*g/(g - 1.0f)+ 0.5f * (u*u + v*v)*res.x)*ny;
            //if (isnan(C->x) or isnan(C->y) or isnan(C->z) or isnan(C->w)){
            //    C->x = 0.0f;
            //    C->y = 0.0f;
            //    C->z = 0.0f;
            //    C->w = 0.0f;
            //}
        }
        """
    else:
        Module_CUDAC_All += """
        __device__ void D(float4 *C, const float4 Uj, const float4 conservative_variables, float nx, float ny, float vl, float vnl,const float g,const float sgn) {
            float g_minus_1 = g - 1.0f;
            float r = sqrtf(Uj.x / conservative_variables.x);
            float ro = r * conservative_variables.x;
            float u = (r * Uj.y / Uj.x + conservative_variables.y / conservative_variables.x) / (r + 1.0f);
            float v = (r * Uj.z / Uj.x + conservative_variables.z / conservative_variables.x) / (r + 1.0f);
            float h = (r * (Uj.w  + g_minus_1 * (Uj.w - 0.5f * (Uj.y * Uj.y + Uj.z * Uj.z)/Uj.x))/Uj.x + (conservative_variables.w + g_minus_1 * (conservative_variables.w - 0.5f * (conservative_variables.y * conservative_variables.y + conservative_variables.z * conservative_variables.z)/conservative_variables.x))/conservative_variables.x) / (r + 1.0f);
            float Vn = nx * u + ny * v;
            float V = 0.5f * (u * u + v * v);
            float c = sqrtf(g_minus_1 * (h - V));
            V = g_minus_1 * V;
            float l1 = (V - c * Vn) * (Uj.x - conservative_variables.x) - (g_minus_1 * u - c * nx) * (Uj.y - conservative_variables.y) - (g_minus_1 * v - c * ny) * (Uj.z - conservative_variables.z) + g_minus_1 * (Uj.w - conservative_variables.w);
            float l2 = (V + c * Vn) * (Uj.x - conservative_variables.x) - (g_minus_1 * u + c * nx) * (Uj.y - conservative_variables.y) - (g_minus_1 * v + c * ny) * (Uj.z - conservative_variables.z) + g_minus_1 * (Uj.w - conservative_variables.w);
            """
        if EntrFix == "No":
            Module_CUDAC_All += """
                float L1 =fabs(Vn);
                float L3 = fabs(Vn + c);
                float L4 = fabs(Vn - c);
                """
        elif EntrFix == "Turkel":
            if LM:
                Module_CUDAC_All += f"""
                    const float M0 = {LM_M0};  
                    float Mn = fabsf(Vn)/c;
                    float phi = fminf(1.0f, fmaxf(Mn, M0));
                
                    c *= phi;
                    
                    const float l_scale = phi;  
                    l1 = l_scale*l1;
                    l2 = l_scale*l2;
                    //float lp = 0.5f * (l1 + l2);// ~dp
                    //float lu = 0.5f * (l2 - l1);// ~du_n
                    //lp *= (phi * phi);
                    //lu *=  phi;
                    //l1 = lp - lu;
                    //l2 = lp + lu;
                    """
            Module_CUDAC_All += """ 
                float SpR = fabs(Vn) + c;
                float L1 = max(fabs(Vn), vl * SpR);
                float L3 = max(fabs(Vn + c), vnl * SpR);
                float L4 = max(fabs(Vn - c), vnl * SpR);
                """
        elif EntrFix == "Harten-Hyman2":  # Mohamed Yousuf 2D Compressible Viscous-Flow Solver on Unstructured Meshes with Linear and Quadratic Reconstruction of Convective Fluxes https://www.cfd-online.com/W/images/a/a7/1stphase.pdf
            Module_CUDAC_All += """
                float L1 = fabs(Vn);
                float L3 = Vn + c;
                float L4 = Vn - c;
                float VnL=conservative_variables.y/conservative_variables.x*nx+conservative_variables.z/conservative_variables.x*nx;
                float VnR=Uj.y/Uj.x*nx+Uj.z/Uj.x*nx;
                float cR=sqrtf(g_minus_1 * g * (Uj.w - 0.5f * (Uj.y * Uj.y + Uj.z * Uj.z)/Uj.x)/Uj.x);
                float cL=sqrtf(g_minus_1 * g * (conservative_variables.w - 0.5f * (conservative_variables.y * conservative_variables.y + conservative_variables.z * conservative_variables.z)/conservative_variables.x)/conservative_variables.x);
                float L3R = VnR + cR;
                float L3L = VnL + cL;
                float L4R = VnR - cR;
                float L4L = VnL - cL;
                float delt3=max(4.0f*(L3R-L3L),0.0f);
                float delt4=max(4.0f*(L4R-L4L),0.0f);
                if (fabs(L3)>=0.5f*delt3){
                    L3=fabs(L3);
                } else {
                    L3=L3*L3/delt3+0.25f*delt3;
                }
                if (fabs(L4)>=0.5f*delt4){
                    L4=fabs(L4);
                } else {
                    L4=L4*L4/delt4+0.25f*delt4;
                }
                """
        elif EntrFix == "Harten-Hyman1":  # Harten A, Hyman JM. Self-adjusting grid methods for one-dimensional hyperbolic conservation laws. https://www.researchgate.net/publication/222438102_Self-Adjusting_Grid_Methods_for_One-Dimensional_Hyperbolic_Conservation_Laws
            Module_CUDAC_All += """
                float L1 = Vn;
                float L3 = Vn + c;
                float L4 = Vn - c;
                float VnL=conservative_variables.y/conservative_variables.x*nx+conservative_variables.z/conservative_variables.x*nx;
                float VnR=Uj.y/Uj.x*nx+Uj.z/Uj.x*nx;
                float cR=sqrtf(g_minus_1 * g * (Uj.w - 0.5f * (Uj.y * Uj.y + Uj.z * Uj.z)/Uj.x)/Uj.x);
                float cL=sqrtf(g_minus_1 * g * (conservative_variables.w - 0.5f * (conservative_variables.y * conservative_variables.y + conservative_variables.z * conservative_variables.z)/conservative_variables.x)/conservative_variables.x);
                float L1R = VnR;
                float L1L = VnL;
                float L3R = VnR + cR;
                float L3L = VnL + cL;
                float L4R = VnR - cR;
                float L4L = VnL - cL;
                float delt1=max(max(L1R-L1,L1-L1L),0.0f);
                float delt3=max(max(L3R-L3,L3-L3L),0.0f);
                float delt4=max(max(L4R-L4,L4-L4L),0.0f);
                if (fabs(L1)>=delt1){
                    L1=fabs(L1);
                } else {
                    L1=delt1;
                }
                if (fabs(L3)>=delt3){
                    L3=fabs(L3);
                } else {
                    L3=delt3;
                }
                if (fabs(L4)>=delt4){
                    L4=fabs(L4);
                } else {
                    L4=delt4;
                }
                """
        Module_CUDAC_All += """
            C->x += (0.5f * L1 * (Uj.x - conservative_variables.x) + 0.25f / (c * c) * (L3 - L1) * l1 + 0.25f / (c * c) * (L4 - L1) * l2)*sgn;
            C->y += (0.5f * L1 * (Uj.y - conservative_variables.y) + 0.25f / (c * c) * (L3 - L1) * l1 * (u + c * nx) + 0.25f / (c * c) * (L4 - L1) * l2 * (u - c * nx))*sgn;
            C->z += (0.5f * L1 * (Uj.z - conservative_variables.z) + 0.25f / (c * c) * (L3 - L1) * l1 * (v + c * ny) + 0.25f / (c * c) * (L4 - L1) * l2 * (v - c * ny))*sgn;
            C->w += (0.5f * L1 * (Uj.w - conservative_variables.w) + 0.25f / (c * c) * (L3 - L1) * l1 * (h + c * Vn) + 0.25f / (c * c) * (L4 - L1) * l2 * (h - c * Vn))*sgn;
        }

        __device__ void FG(const float4 conservative_variables,const float g,const float nx,const float ny, float4 *C) {
            float p = (g - 1.0f) * (conservative_variables.w - 0.5f * (conservative_variables.y * conservative_variables.y + conservative_variables.z * conservative_variables.z)/ conservative_variables.x) ;
            C->x +=  conservative_variables.y*nx+conservative_variables.z*ny;
            C->y += (conservative_variables.y * conservative_variables.y / conservative_variables.x + p)*nx+(conservative_variables.y * conservative_variables.z / conservative_variables.x)*ny;
            C->z += (conservative_variables.y * conservative_variables.z / conservative_variables.x)*nx+(conservative_variables.z * conservative_variables.z / conservative_variables.x + p)*ny;
            C->w += conservative_variables.y/ conservative_variables.x*(conservative_variables.w + p )*nx+conservative_variables.z/ conservative_variables.x * (conservative_variables.w  + p )*ny;
        }"""
    Module_CUDAC_All += """
    __device__ void Fn( int cell, int n, float4 *J_Face, const float4 conservative_variables, const float4 Un, const float* Bounds, float nx, float ny, const float g""" + (
        """,const float2 r,const float2 gradU,const float2 gradUn,const float2 gradV,const float2 gradVn,const float2 gradT,const float2 gradTn""" if ViscFlow else "") + """) {
        float4 C = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sgn=-1.0f;
        if (n != cell) {"""
    if SolvType == "Exact Godunov":
        Module_CUDAC_All += """
                GodunovExactFlux(Un, conservative_variables,g,nx,ny,&C);"""
    else:
        if EntrFix == "Turkel":
            Module_CUDAC_All += f"""
                float vl={str(vl)}f;
                float vnl={str(vnl)}f;
                """
        else:
            Module_CUDAC_All += """
                float vl=0.1f;
                float vnl=0.2f;
                """
        Module_CUDAC_All += """
                FG(conservative_variables, g, nx,ny,&C);
                FG(Un, g, nx,ny,&C);
                C.x*=0.5f;
                C.y*=0.5f;
                C.z*=0.5f;
                C.w*=0.5f;
                D(&C, Un, conservative_variables, nx, ny, vl, vnl, g,sgn);//0.1f, 0.2f"""
    if ViscFlow:
        Module_CUDAC_All += """
                float l=sqrtf(r.x*r.x+r.y*r.y);
                ViscFlux(nx,ny,g,r,l,conservative_variables,Un,gradU,gradUn,gradV,gradVn,gradT,gradTn,&C,-1.0f,0);"""
    Module_CUDAC_All += """
        } else {
            if (Bounds[0] == 0) {
                float4 Utmp=make_float4(conservative_variables.x, -conservative_variables.y, -conservative_variables.z, conservative_variables.w);"""
    if SolvType == "Exact Godunov":
        Module_CUDAC_All += """
                    GodunovExactFlux(conservative_variables, Utmp,g,nx,ny,&C);"""
    else:
        Module_CUDAC_All += """
                    float p = (g - 1.0f) * (conservative_variables.w * conservative_variables.x - 0.5f * (conservative_variables.y * conservative_variables.y + conservative_variables.z * conservative_variables.z)) / conservative_variables.x;
                    C.x = 0.0f;
                    C.y = nx * p;
                    C.z = ny * p;
                    C.w = 0.0f;"""
    if ViscFlow:
        Module_CUDAC_All += """
                    float l=sqrtf(r.x*r.x+r.y*r.y);
                    ViscFlux(nx,ny,g,r,l,Utmp,conservative_variables,gradUn,gradU,gradVn,gradV,gradTn,gradT,&C,-1.0f,1);"""
    Module_CUDAC_All += """
            } else if (Bounds[0] == 1) {
                float bnds[13];
                for (int i = 0; i < 13; i++) {
                    bnds[i]=Bounds[i];
                }
                float4 Utmp=make_float4(bnds[1], bnds[2], bnds[3], bnds[4]);"""
    if SolvType == "Exact Godunov":
        Module_CUDAC_All += """
                    GodunovExactFlux(conservative_variables, Utmp,g,nx,ny,&C);"""
    else:
        Module_CUDAC_All += """
                    FG(conservative_variables, g, nx,ny,&C);
                    C.x+=bnds[5]*nx+bnds[9]*ny;
                    C.y+=bnds[6]*nx+bnds[10]*ny;
                    C.z+=bnds[7]*nx+bnds[11]*ny;
                    C.w+=bnds[8]*nx+bnds[12]*ny;
                    C.x*=0.5f;
                    C.y*=0.5f;
                    C.z*=0.5f;
                    C.w*=0.5f;
                    D(&C, conservative_variables, Utmp, nx, ny, 0.0f, 0.0f, g,sgn);"""
    if ViscFlow:
        Module_CUDAC_All += """
                    float l=sqrtf(r.x*r.x+r.y*r.y);
                    ViscFlux(nx,ny,g,r,l,Utmp,conservative_variables,gradUn,gradU,gradVn,gradV,gradTn,gradT,&C,-1.0f,1);"""
    Module_CUDAC_All += """
                } else if (Bounds[0] == 2) {
                    float bnds[13];
                    for (int i = 0; i < 13; i++) {
                        bnds[i]=Bounds[i];
                    }
                    float s=-1.0;
                    float ro = bnds[1];
                    float u = bnds[2]/bnds[1];
                    float v = bnds[3]/bnds[1];
                    float p = (g-1.0f)*(bnds[4]-0.5f*ro*(u*u+v*v));
                    float ro0 = conservative_variables.x;
                    float u0 = conservative_variables.y/conservative_variables.x;
                    float v0 = conservative_variables.z/conservative_variables.x;
                    float p0 = (g-1.0f)*(conservative_variables.w-0.5f*ro0*(u0*u0+v0*v0));
                    float c0 = sqrtf(g*p0/ro0);
                    float Vn0 = s*(nx*u0+ny*v0);
                    float Vt0 = s*(-ny*u0+nx*v0);
                    float ro_g = 0.0f;
                    float u_g = 0.0f;
                    float v_g = 0.0f;
                    float p_g = 0.0f;
                    float Vn_g = 0.0f;
                    float Vt_g = 0.0f;
                    float c_num=c0;
                    """
    if LM and EntrFix == "Turkel" and SolvType == "Roe":
        Module_CUDAC_All +=f""" 
                    c_num *= fminf(1.0f, fmaxf(fabsf(Vn0)/c0, {LM_M0}));
                    """
    Module_CUDAC_All +="""
                    float a_sin = 0.5f;
                    float a_sout = 0.1f;
                    float blend = 0.05f*c_num;
                    if (Vn0>c_num){ //supersonic out
                        p_g = p0;
                        ro_g = ro0;
                        u_g = u0;
                        v_g = v0;
                    } else if (Vn0<-c_num){ //supersonic in
                        p_g = p;
                        ro_g = ro;
                        u_g = u;
                        v_g = v;
                    } else if (Vn0>blend) { //subsonic out
                        //p_g = p; 
                        //ro_g = ro0+(p_g-p0)/(c0*c0);
                        p_g = p0+a_sout*(p-p0);
                        ro_g = ro0;
                        Vn_g = Vn0+(p0-p)/(ro0*c0);
                        Vt_g = Vt0;
                        u_g = s*(nx*Vn_g-ny*Vt_g);
                        v_g = s*(ny*Vn_g+nx*Vt_g);
                    } else if (Vn0<-blend) { //subsonic in
                        p_g = p0+a_sin*(p-p0);
                        ro_g = ro;
                        u_g = u;
                        v_g = v;
                    } else { //subsonic blend
                        float t = 0.5f*(Vn0/blend+1.0f);
                        t=t*t*(3.0f-2.0f*t);
                        Vn_g = Vn0+t*(p0-p)/(ro0*c0);
                        Vt_g = Vt0;
                        //p_g = (1.0f-t)*(p0+a_sin*(p-p0))+t*p;
                        //ro_g = (1.0f-t)*ro+t*(ro0+(p_g-p0)/(c0*c0));
                        p_g = (1.0f-t)*(p0+a_sin*(p-p0))+t*(p0+a_sout*(p-p0));
                        ro_g = (1.0f-t)*ro+t*ro0;
                        u_g = s*(nx*Vn_g-ny*Vt_g);
                        v_g = s*(ny*Vn_g+nx*Vt_g);
                    }

                    float4 Utmp=make_float4(ro_g, ro_g*u_g, ro_g*v_g, p_g/(g-1)+0.5f*ro_g*(u_g*u_g+v_g*v_g));
                    """
    if SolvType == "Exact Godunov":
        Module_CUDAC_All += """
                        GodunovExactFlux(conservative_variables, Utmp,g,nx,ny,&C);"""
    else:
        if EntrFix == "Turkel":
            Module_CUDAC_All += f"""
                        float vl={str(vl)}f;
                        float vnl={str(vnl)}f;
                        """
        else:
            Module_CUDAC_All += """
                        float vl=0.1f;
                        float vnl=0.2f;
                        """
        Module_CUDAC_All += """
                        FG(conservative_variables, g, nx,ny,&C);
                        FG(Utmp, g, nx,ny,&C);
                        C.x*=0.5f;
                        C.y*=0.5f;
                        C.z*=0.5f;
                        C.w*=0.5f;
                        D(&C, conservative_variables, Utmp, nx, ny, vl, vnl, g,sgn);"""
    if ViscFlow:
        Module_CUDAC_All += """
                        float l=sqrtf(r.x*r.x+r.y*r.y);
                        ViscFlux(nx,ny,g,r,l,Utmp,conservative_variables,gradUn,gradU,gradVn,gradV,gradTn,gradT,&C,-1.0f,1);"""
    Module_CUDAC_All += """
            }
        }
        J_Face->x = C.x;
        J_Face->y = C.y;
        J_Face->z = C.z;
        J_Face->w = C.w;
    }"""
    Module_CUDAC_All += """
    __global__ void LoopFaces(float4 *__restrict__ J_Face, const float4 *__restrict__ conservative_variables,const int*__restrict__  face_from_cell, const int*__restrict__  BoundsMap, const float*__restrict__  Bounds, const int*__restrict__  boundary_face_from_face, const int*__restrict__  boundary_faces, const float2 *__restrict__ normals, const int2 *__restrict__ cell_from_face, const float g, const int NF""" + (
        """,const float2 *__restrict__ CellCentre,const float2 *__restrict__ gradU,const float2 *__restrict__ gradV,const float2 *__restrict__ gradT,const float2 *__restrict__ nodes,const int *faces,const float *__restrict__ face_lengths""" if ViscFlow else "") + """) {
        int face = blockIdx.x * blockDim.x + threadIdx.x;
        if (face < NF) {
            int Bfff=boundary_face_from_face[face]; 
            float2 norm = normals[face];
            int2 cff = cell_from_face[face];
            float nx = norm.x;
            float ny = norm.y;
            int cell = cff.x;
            int n = cff.y;
            int b = (cell == n) ? BoundsMap[Bfff] : -10;"""
    if ViscFlow:
        Module_CUDAC_All += """
                float2 cc=CellCentre[cell];
                float2 gradu=gradU[cell];
                float2 gradv=gradV[cell];
                float2 gradt=gradT[cell];
                float2 ccn;
                float2 gradun;
                float2 gradvn;
                float2 gradtn;
                float2 r;
                if (b==-10){
                    ccn=CellCentre[n];
                    r=make_float2((ccn.x-cc.x),(ccn.y-cc.y));
                    gradun=gradU[n];
                    gradvn=gradV[n];
                    gradtn=gradT[n];
                } else{
                    //float2 fn1=nodes[faces[2*face]];
                    //float2 fn2=nodes[faces[2*face+1]];
                    //float2 dfn=make_float2(fn2.x-fn1.x,fn2.y-fn1.y);
                    //float a=((cc.x-fn1.x)*dfn.y+dfn.x*(cc.y-fn1.y))/(dfn.x*dfn.x+dfn.y*dfn.y);
                    //r=make_float2(2.0f*a*dfn.y,2.0f*a*dfn.x);
                    //float2 facecentre=make_float2(0.5f*(fn1.x+fn2.x),0.5f*(fn1.y+fn2.y));
                    //r=make_float2(2.0f*(cc.x-facecentre.x),2.0f*(cc.y-facecentre.y));
                    r=make_float2(0.0f,0.0f);
                    gradun=make_float2(0.0f,0.0f);
                    gradvn=make_float2(0.0f,0.0f);
                    gradtn=make_float2(0.0f,0.0f);
                }
            Fn(cell, n, &J_Face[face], conservative_variables[cell], conservative_variables[n], &Bounds[b * (13 )], nx, ny, g,r,gradu,gradun,gradv,gradvn,gradt,gradtn);"""
    else:
        Module_CUDAC_All += """
            Fn(cell, n, &J_Face[face], conservative_variables[cell], conservative_variables[n], &Bounds[b * (13 )], nx, ny, g);"""

    Module_CUDAC_All += """
        }
    }"""

    if ViscFlow:
        if MixedMesh:
            Module_CUDAC_All += """
            __global__ void ComputeGrad(float2 *gradU,float2 *gradV,float2 *gradT,const float4 *conservative_variables, const int4 *face_from_cell, const float4 *normals_signs, const float *face_lengths, const float *cell_areas, const int4 *NeighbourCells,const float2 *normals, const int* BoundsMap, const float* Bounds, const int* boundary_face_from_face,const float g, const int NC,const int *nface_of_cell) {
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i < NC) {
                    int nface = nface_of_cell[i];
                    int4 f = face_from_cell[i]; 

                    float4 n = normals_signs[i];

                    int4 nbcell = NeighbourCells[i];

                    float s = cell_areas[i];
                    float4 u = conservative_variables[i];
                    float4 un[4];

                    if (nbcell.x<0){
                        int b = BoundsMap[boundary_face_from_face[f.x]];
                        if (Bounds[b *13]==0){
                            un[0]=make_float4(u.x, -u.y, -u.z, u.w );
                        } else {
                            un[0]=make_float4(Bounds[b *13+1], Bounds[b *13+2], Bounds[b *13+3], Bounds[b *13+4]);
                        }
                    } else {
                        un[0] = conservative_variables[nbcell.x];
                    }
                    if (nbcell.y<0){
                        int b = BoundsMap[boundary_face_from_face[f.y]];
                        if (Bounds[b *13]==0){
                            un[1]=make_float4(u.x, -u.y, -u.z, u.w );
                        } else {
                            un[1]=make_float4(Bounds[b *13+1], Bounds[b *13+2], Bounds[b *13+3], Bounds[b *13+4]);
                        }
                    } else {
                        un[1] = conservative_variables[nbcell.y];
                    }
                    if (nbcell.z<0){
                        int b = BoundsMap[boundary_face_from_face[f.z]];
                        if (Bounds[b *13]==0){
                            un[2]=make_float4(u.x, -u.y, -u.z, u.w );
                        } else {
                            un[2]=make_float4(Bounds[b *13+1], Bounds[b *13+2], Bounds[b *13+3], Bounds[b *13+4]);
                        }
                    } else {
                        un[2] = conservative_variables[nbcell.z];
                    }
                    if (nface==4){
                        if (nbcell.w<0){
                            int b = BoundsMap[boundary_face_from_face[f.w]];
                            if (Bounds[b *13]==0){
                                un[3]=make_float4(u.x, -u.y, -u.z, u.w );
                            } else {
                                un[3]=make_float4(Bounds[b *13+1], Bounds[b *13+2], Bounds[b *13+3], Bounds[b *13+4]);
                            }
                        } else {
                            un[3] = conservative_variables[nbcell.w];
                        }
                    }


                    n.x = n.x  * face_lengths[f.x];
                    n.y  = n.y  * face_lengths[f.y];
                    n.z  = n.z  * face_lengths[f.z];
                    if (nface==4){
                        n.w  = n.w  * face_lengths[f.w];
                    }
                    float2 norm[4];
                    norm[0] = normals[f.x];
                    norm[1] = normals[f.y];
                    norm[2] = normals[f.z];
                    if (nface==4){
                        norm[3]  = normals[f.w];
                    }

                    float T[4];
                    for (int j = 0; j < nface; j++) {
                        T[j] = g * (g - 1.0f) * (un[j].w * un[j].x - 0.5f * (un[j].y*un[j].y + un[j].z*un[j].z)) / (un[j].x*un[j].x);
                    }


                    float2 grad;
                    if (nface==4){
                        grad.x = 0.5f*(T[0]*norm[0].x*n.x+T[1]*norm[1].x*n.y+T[2]*norm[2].x*n.z+T[3]*norm[3].x*n.w)/s; 
                        grad.y = 0.5f*(T[0]*norm[0].y*n.x+T[1]*norm[1].y*n.y+T[2]*norm[2].y*n.z+T[3]*norm[3].y*n.w)/s;
                    } else {
                        grad.x = 0.5f*(T[0]*norm[0].x*n.x+T[1]*norm[1].x*n.y+T[2]*norm[2].x*n.z)/s; 
                        grad.y = 0.5f*(T[0]*norm[0].y*n.x+T[1]*norm[1].y*n.y+T[2]*norm[2].y*n.z)/s;
                    }
                    gradT[i]=grad;
                    if (nface==4){
                        grad.x = 0.5f*(un[0].y/un[0].x*norm[0].x*n.x+un[1].y/un[1].x*norm[1].x*n.y+un[2].y/un[2].x*norm[2].x*n.z+un[3].y/un[3].x*norm[3].x*n.w)/s;
                        grad.y = 0.5f*(un[0].y/un[0].x*norm[0].y*n.x+un[1].y/un[1].x*norm[1].y*n.y+un[2].y/un[2].x*norm[2].y*n.z+un[3].y/un[3].x*norm[3].y*n.w)/s;
                    } else {
                        grad.x = 0.5f*(un[0].y/un[0].x*norm[0].x*n.x+un[1].y/un[1].x*norm[1].x*n.y+un[2].y/un[2].x*norm[2].x*n.z)/s;
                        grad.y = 0.5f*(un[0].y/un[0].x*norm[0].y*n.x+un[1].y/un[1].x*norm[1].y*n.y+un[2].y/un[2].x*norm[2].y*n.z)/s;
                    }
                    gradU[i]=grad;
                    if (nface==4){
                        grad.x = 0.5f*(un[0].z/un[0].x*norm[0].x*n.x+un[1].z/un[1].x*norm[1].x*n.y+un[2].z/un[2].x*norm[2].x*n.z+un[3].z/un[3].x*norm[3].x*n.w)/s;
                        grad.y = 0.5f*(un[0].z/un[0].x*norm[0].y*n.x+un[1].z/un[1].x*norm[1].y*n.y+un[2].z/un[2].x*norm[2].y*n.z+un[3].z/un[3].x*norm[3].y*n.w)/s;
                    } else {
                        grad.x = 0.5f*(un[0].z/un[0].x*norm[0].x*n.x+un[1].z/un[1].x*norm[1].x*n.y+un[2].z/un[2].x*norm[2].x*n.z)/s;
                        grad.y = 0.5f*(un[0].z/un[0].x*norm[0].y*n.x+un[1].z/un[1].x*norm[1].y*n.y+un[2].z/un[2].x*norm[2].y*n.z)/s;
                    }
                    gradV[i]=grad;
                }
            }
            """
        else:
            Module_CUDAC_All += """
            __global__ void ComputeGrad(float2 *gradU,float2 *gradV,float2 *gradT,const float4 *conservative_variables, const int *face_from_cell, const float *normals_signs, const float *face_lengths, const float *cell_areas, const int *NeighbourCells,const float2 *normals, const int* BoundsMap, const float* Bounds, const int* boundary_face_from_face,const float g, const int NC) {
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i < NC) {
            		int cfind =i * 3;
            		int f0 = face_from_cell[cfind]; 
                    int f1 = face_from_cell[cfind + 1];
                    int f2 = face_from_cell[cfind + 2];
                    float n0 = normals_signs[cfind];
                    float n1 = normals_signs[cfind + 1];
                    float n2 = normals_signs[cfind + 2];
                    int nbcell0 = NeighbourCells[cfind];
            		int nbcell1 = NeighbourCells[cfind+1];
            		int nbcell2 = NeighbourCells[cfind+2];
            		float s = cell_areas[i];
            		float4 u = conservative_variables[i];
                    float4 u0;
            		float4 u1;
            		float4 u2;
                    if (nbcell0<0){
                        int b = BoundsMap[boundary_face_from_face[f0]];
                        if (Bounds[b *13]==0){
                            u0=make_float4(u.x, -u.y, -u.z, u.w );
                        } else {
                            u0=make_float4(Bounds[b *13+1], Bounds[b *13+2], Bounds[b *13+3], Bounds[b *13+4]);
                        }
                    } else {
                        u0 = conservative_variables[nbcell0];
                    }
                    if (nbcell1<0){
                        int b = BoundsMap[boundary_face_from_face[f1]];
                        if (Bounds[b *13]==0){
                            u1=make_float4(u.x, -u.y, -u.z, u.w );
                        } else {
                            u1=make_float4(Bounds[b *13+1], Bounds[b *13+2], Bounds[b *13+3], Bounds[b *13+4]);
                        }
                    } else {
                        u1 = conservative_variables[nbcell1];
                    }
                    if (nbcell2<0){
                        int b = BoundsMap[boundary_face_from_face[f2]];
                        if (Bounds[b *13]==0){
                            u2=make_float4(u.x, -u.y, -u.z, u.w );
                        } else {
                            u2=make_float4(Bounds[b *13+1], Bounds[b *13+2], Bounds[b *13+3], Bounds[b *13+4]);
                        }
                    } else {
                        u2 = conservative_variables[nbcell2];
                    }


                    n0 = n0 * face_lengths[f0];
                    n1 = n1 * face_lengths[f1];
                    n2 = n2 * face_lengths[f2];

            		float2 norm0 = normals[f0];
            		float2 norm1 = normals[f1];
            		float2 norm2 = normals[f2];

            		//float T = g * (g - 1.0f) * (u.w * u.x - 0.5f * (u.y*u.y + u.z*u.z)) / (u.x*u.x); //* ref_T;
            		float T0 = g * (g - 1.0f) * (u0.w * u0.x - 0.5f * (u0.y*u0.y + u0.z*u0.z)) / (u0.x*u0.x);
            		float T1 = g * (g - 1.0f) * (u1.w * u1.x - 0.5f * (u1.y*u1.y + u1.z*u1.z)) / (u1.x*u1.x);
            		float T2 = g * (g - 1.0f) * (u2.w * u2.x - 0.5f * (u2.y*u2.y + u2.z*u2.z)) / (u2.x*u2.x);

            		float2 grad;
            		grad.x = 0.5f*(T0*norm0.x*n0+T1*norm1.x*n1+T2*norm2.x*n2)/s; //0.5f*((T+T0)*norm0*n0+(T+T1)*norm1*n1+(T+T2)*norm2*n2)
            		grad.y = 0.5f*(T0*norm0.y*n0+T1*norm1.y*n1+T2*norm2.y*n2)/s;
                    gradT[i]=make_float2(0.0f,0.0f);
                    if (not(isnan(grad.x) or isnan(grad.x))){
                		gradT[i]=grad;
                    }
            		grad.x = 0.5f*(u0.y/u0.x*norm0.x*n0+u1.y/u1.x*norm1.x*n1+u2.y/u2.x*norm2.x*n2)/s;
            		grad.y = 0.5f*(u0.y/u0.x*norm0.y*n0+u1.y/u1.x*norm1.y*n1+u2.y/u2.x*norm2.y*n2)/s;
            		//gradU[i]=grad;
                    gradU[i]=make_float2(0.0f,0.0f);
                    if (not(isnan(grad.x) or isnan(grad.x))){
                		gradU[i]=grad;
                    }
            		grad.x = 0.5f*(u0.z/u0.x*norm0.x*n0+u1.z/u1.x*norm1.x*n1+u2.z/u2.x*norm2.x*n2)/s;
            		grad.y = 0.5f*(u0.z/u0.x*norm0.y*n0+u1.z/u1.x*norm1.y*n1+u2.z/u2.x*norm2.y*n2)/s;
            		//gradV[i]=grad;
                    gradV[i]=make_float2(0.0f,0.0f);
                    if (not(isnan(grad.x) or isnan(grad.x))){
                		gradV[i]=grad;
                    }
            	}
            }"""
    if MixedMesh:
        Module_CUDAC_All += """
        __global__ void UpdateU(float4 *__restrict__ U_new, const float4 *__restrict__ conservative_variables,const float4 *__restrict__ J_Face, const float *__restrict__ dts, const float *__restrict__ dt, const int PseudoTime, const float a, const float b, const float c, const int4 *__restrict__ face_from_cell, const float4 *__restrict__ normals_signs, const float *__restrict__ face_lengths, const float *__restrict__ cell_areas, const int NC,const int *__restrict__ nface_of_cell) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < NC) {
                int nface = nface_of_cell[i];
                int4 f = face_from_cell[i];
                float4 n = normals_signs[i];
        
                float4 Uprev = b==0.0f ? make_float4(0.0f,0.0f,0.0f,0.0f) : U_new[i];
                float4 Unew;
                float4 j[4];

                n.x = n.x * face_lengths[f.x];
                j[0]=J_Face[f.x];
                n.y = n.y * face_lengths[f.y];
                j[1]=J_Face[f.y];
                n.z = n.z * face_lengths[f.z];
                j[2]=J_Face[f.z];
                if (nface ==4) {
                    n.w = n.w * face_lengths[f.w];
                    j[3]=J_Face[f.w];
                }
                float dts_i=dts[i];
                float dt_loc=*dt;
                float s = cell_areas[i];

                float4 Uold=conservative_variables[i];


                Unew.x=j[0].x * n.x;
                Unew.y=j[0].y * n.x;
                Unew.z=j[0].z * n.x;
                Unew.w=j[0].w * n.x;

                Unew.x=fmaf(j[1].x, n.y,Unew.x);
                Unew.y=fmaf(j[1].y, n.y,Unew.y);
                Unew.z=fmaf(j[1].z, n.y,Unew.z);
                Unew.w=fmaf(j[1].w, n.y,Unew.w);

                Unew.x=fmaf(j[2].x, n.z, Unew.x);
                Unew.y=fmaf(j[2].y, n.z, Unew.y);
                Unew.z=fmaf(j[2].z, n.z, Unew.z);
                Unew.w=fmaf(j[2].w, n.z, Unew.w);

                if (nface ==4) {
                    Unew.x=fmaf(j[3].x, n.w, Unew.x);
                    Unew.y=fmaf(j[3].y, n.w, Unew.y);
                    Unew.z=fmaf(j[3].z, n.w, Unew.z);
                    Unew.w=fmaf(j[3].w, n.w, Unew.w);
                }

                float Dt = PseudoTime==1 ? dts_i : dt_loc;
                float k = -c * Dt / s;
                Unew.x=fmaf(k,Unew.x,a*Uold.x);
                Unew.y=fmaf(k,Unew.y,a*Uold.y);
                Unew.z=fmaf(k,Unew.z,a*Uold.z);
                Unew.w=fmaf(k,Unew.w,a*Uold.w);
                
                Unew.x=fmaf(b,Uprev.x,Unew.x);
                Unew.y=fmaf(b,Uprev.y,Unew.y);
                Unew.z=fmaf(b,Uprev.z,Unew.z);
                Unew.w=fmaf(b,Uprev.w,Unew.w);

                U_new[i]=Unew;

                //Unew.x=s;
                //Unew.y=Dt;
                //Unew.z=a;
                //Unew.w=k;
                //U_new[i]=Unew;
            }
        }
        """
    else:
        Module_CUDAC_All += """
        __global__ void UpdateU(float4 *__restrict__ U_new, const float4 *__restrict__ conservative_variables, const float4 *__restrict__ J_Face, const float *__restrict__ dts, const float *__restrict__ dt, const int PseudoTime, const float a, const float b, const float c, const int *__restrict__ face_from_cell, const float *__restrict__ normals_signs, const float *__restrict__ face_lengths, const float *__restrict__ cell_areas, const int NC) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < NC) {
                int cfind =i * 3;

                int f0 = face_from_cell[cfind]; 
                int f1 = face_from_cell[cfind + 1];
                int f2 = face_from_cell[cfind + 2];
                float n0 = normals_signs[cfind];
                float n1 = normals_signs[cfind + 1];
                float n2 = normals_signs[cfind + 2];
                
                float4 Uprev = b==0.0f ? make_float4(0.0f,0.0f,0.0f,0.0f) : U_new[i];

                float4 Unew;

                n0 = n0 * face_lengths[f0];
                float4 j0=J_Face[f0];
                n1 = n1 * face_lengths[f1];
                float4 j1=J_Face[f1];
                n2 = n2 * face_lengths[f2];
                float4 j2=J_Face[f2];

                float dts_i=dts[i];
                float dt_loc=*dt;
                float s = cell_areas[i];

                float4 Uold=conservative_variables[i];


                Unew.x=j0.x * n0;
                Unew.y=j0.y * n0;
                Unew.z=j0.z * n0;
                Unew.w=j0.w * n0;

                Unew.x=fmaf(j1.x,n1,Unew.x);
                Unew.y=fmaf(j1.y,n1,Unew.y);
                Unew.z=fmaf(j1.z,n1,Unew.z);
                Unew.w=fmaf(j1.w,n1,Unew.w);

                Unew.x=fmaf(j2.x, n2, Unew.x);
                Unew.y=fmaf(j2.y, n2, Unew.y);
                Unew.z=fmaf(j2.z, n2, Unew.z);
                Unew.w=fmaf(j2.w, n2, Unew.w);

                float Dt = PseudoTime==1 ? dts_i : dt_loc;
                float k = -c * Dt / s;
                Unew.x=fmaf(k,Unew.x,a*Uold.x);
                Unew.y=fmaf(k,Unew.y,a*Uold.y);
                Unew.z=fmaf(k,Unew.z,a*Uold.z);
                Unew.w=fmaf(k,Unew.w,a*Uold.w);
                
                Unew.x=fmaf(b,Uprev.x,Unew.x);
                Unew.y=fmaf(b,Uprev.y,Unew.y);
                Unew.z=fmaf(b,Uprev.z,Unew.z);
                Unew.w=fmaf(b,Uprev.w,Unew.w);

                

                U_new[i]=Unew;
            }
        }
        """
    Module_CUDAC_All += """
    }"""
    #print(Module_CUDAC_All )
    return Module_CUDAC_All

def create_1d_bounds_generator(BC, g, ref_ro, ref_c):
    devFuncs = ""
    devFuncG = "__device__ float devFuncG(float t) { return " + str(g) + "; }\n"
    devFuncsTable = ""
    Types = ""
    NB = len(BC)
    for i in range(len(BC)):
        Types += str(np.float32(int(BC[i][0]))) + "f,"
        for j in range(4):
            devFuncs += "__device__ float func" + str(i * 4 + j) + "(float t) { return " + str(BC[i][j + 1]) + "; }\n"
            devFuncsTable += f"func{i * 4 + j},"
    devFuncsTable = devFuncsTable[:-1]
    Types = Types[:-1]
    Module_CUDAC = '\nextern "C" {\n'
    Module_CUDAC += devFuncG
    Module_CUDAC += devFuncs
    Module_CUDAC += "typedef float(*devFunc)(float t);\n"
    Module_CUDAC += "__device__ devFunc funcTable[] = { " + devFuncsTable + " };\n"
    Module_CUDAC += "__device__ float Types[] = { " + Types + " };\n"
    Module_CUDAC += "__device__ float Ref[] = { " + str(np.float32(ref_ro)) + "f," + str(np.float32(ref_c)) + "f };\n"
    Module_CUDAC += """__global__ void CreateBoundsCUDA(const float *t,float *Bounds) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i<""" + str(NB)

    Module_CUDAC += """){
            float ro_=funcTable[i*4](*t)/Ref[0];
            float u_=funcTable[i*4+1](*t)/Ref[1];
            float v_=funcTable[i*4+2](*t)/Ref[1];
            float p_=funcTable[i*4+3](*t)/Ref[1]/Ref[1]/Ref[0];
            float g_=devFuncG(*t);
            float E_=p_/(g_-1.0f)/ro_+0.5f*(u_*u_+v_*v_);
            Bounds[i*13]=Types[i];
            Bounds[i*13+1]=ro_;
            Bounds[i*13+2]=ro_*u_;
            Bounds[i*13+3]=ro_*v_;
            Bounds[i*13+4]=ro_*E_;
            Bounds[i*13+5]=ro_*u_;
            Bounds[i*13+6]=u_*u_*ro_+p_;
            Bounds[i*13+7]=ro_*u_*v_;
            Bounds[i*13+8]=ro_*u_*(E_+p_/ro_);
            Bounds[i*13+9]=ro_*v_;
            Bounds[i*13+10]=ro_*u_*v_;
            Bounds[i*13+11]=v_*v_*ro_+p_;
            Bounds[i*13+12]=ro_*v_*(E_+p_/ro_);
        }
    }
    }
    """
    #print(Module_CUDAC)
    module = cp.RawModule(code=Module_CUDAC)
    CreateBoundsCUDA = module.get_function('CreateBoundsCUDA')
    return CreateBoundsCUDA