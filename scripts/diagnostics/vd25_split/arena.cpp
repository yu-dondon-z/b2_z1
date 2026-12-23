// CPU batch rollouts for offline training only. No robot, device SDK, or network.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <omp.h>

// libc also exports an unrelated POSIX regex symbol called advance.
extern "C" __attribute__((visibility("hidden"))) void advance(double*, const double*, double);

namespace {
using std::max;
using std::min;
using std::abs;
constexpr int mapq[18] = {0,3,6,9,1,4,7,10,12,2,5,8,11,13,14,15,16,17};
constexpr int arm[6] = {8,13,14,15,16,17};
constexpr double dt=.002;
constexpr int mem=128;
constexpr int channels=77;
constexpr int fields=36;
inline double cl(double a, double l, double h){return min(h,max(l,a));}
inline double ramp(double t){t=cl(t,0.,1.);return t*t*(3.-2.*t);}
inline double s5(double t){t=cl(t,0.,1.);return t*t*t*(10.+t*(-15.+t*6.));}
template<int N> void take(double(&v)[N],const double*& p){std::copy_n(p,N,v);p+=N;}
struct Command { double a[18], kp[18], kd[18]; };
struct Pose { double q[25], v[24]; };
struct Env {
    mjModel* m;
    mjData* d;
    double bias[6], state[12], in[30], entry[18], kp[18], kd[18], init[18], q0[18], limits[36], preview[6], start[7];
    double weights[48], coeff[4], goal[3], quat[4], last_change[18];
    int feet[4],tube,tcp;
    int delay,armdelay,interval,lag,elapsed,sense,previous,event,trip;
    int nextcamera,captured;
    double tangent[3];
    double innovation, peak, gap, armfactor;
    double road[1101]; // -3 to +8 m, 1 cm
    Command history[mem];
    Pose samples[512];
    double curve(double x) const {
        double z=cl((x+3.)*100.,0.,1099.999);
        int j=int(z);
        return road[j]+(road[j+1]-road[j])*(z-j);
    }
    void record(){
        Pose& p=samples[elapsed%512]; std::copy_n(d->qpos,25,p.q);std::copy_n(d->qvel,24,p.v);
    }
    void initState(mjModel* model, mjData* data, const double* p){
        m=model;d=data;
        mj_resetData(m,d);
        std::copy_n(p,25,d->qpos);p+=25;std::copy_n(p,24,d->qvel);p+=24;
        std::copy_n(p,24,d->qacc_warmstart);p+=24;std::copy_n(p,18,d->ctrl);p+=18;
        std::copy_n(p,18,d->actuator_force);p+=18;
        take(state,p);take(in,p);take(bias,p);take(entry,p);take(kp,p);take(kd,p);
        take(preview,p);take(start,p);take(q0,p);take(limits,p);
        for(int& f : feet) f=int(*p++);
        tube=int(*p++);tcp=int(*p++);
        take(weights,p);take(road,p);
        delay=int(*p++);armdelay=int(*p++);interval=int(*p++);lag=int(*p++);
        nextcamera=int(*p++);
        elapsed=previous=sense=trip=0; event=-9999;innovation=peak=armfactor=0;gap=1.;
        std::copy_n(start,3,goal);std::copy_n(start+3,4,quat);
        std::fill_n(last_change,18,0.);
        for(int i=0;i<18;++i) init[i]=d->qpos[7+mapq[i]];
        for(auto& c:history){std::copy_n(entry,18,c.a);std::copy_n(kp,18,c.kp);std::copy_n(kd,18,c.kd);}
        record();
    }
    void camera(const float* noise) {
        if(elapsed>0 && elapsed<nextcamera) return;
        if(elapsed>0) nextcamera+=interval;
        const auto &s=samples[max(0,nextcamera-interval-lag)%512];
        captured=nextcamera-interval-lag;
        double r[9];mju_quat2Mat(r,s.q+3);
        // Synthetic local camera fit at the closest supported rear segment.
        // It uses an older pose and only the local chord, plus sensor noise.
        double rear=s.q[0]-.90;
        double slope=(curve(rear+.12)-curve(rear-.12))/.24;
        slope+=noise?cl(3.*noise[2]+.40*noise[0],-.085,.085):0.;
        for(int i=0;i<3;++i)tangent[i]=r[i]+slope*r[3+i];
        mju_normalize3(tangent);
        const double theta=std::atan2(r[3],r[0]);
        double phi[12]={1.,r[6],r[7],s.q[2]-.51};
        constexpr double xs[8]={-1.12,0,.25,.5,.75,1.,1.25,1.50};
        for(int i=0;i<8;++i)
            phi[4+i]=(curve(s.q[0]+xs[i])-s.q[1]-std::sin(theta)*xs[i])*std::cos(theta);
        for(int i=0;i<4;++i){
            coeff[i]=noise?noise[i]:0.;
            for(int j=0;j<12;++j) coeff[i]+=weights[12*i+j]*phi[j];
        }
        coeff[0]=cl(coeff[0],-.8,.8);
    }
    void observe(float* x,const float* noise){
        camera(noise);
        const auto& s=samples[sense%512];
        double r[9];mju_quat2Mat(r,s.q+3);
        double t=elapsed*dt,b=s5(max(0.,t-.02)/2.),v=b*ramp(t/2.);
        x[0]=.2*v;x[1]=0.;x[2]=v*coeff[0]*(1.-.7*ramp((t-.8)/.8));
        double change[3];
        for(int i=0;i<3;++i){
            double z=start[i]+b*(coeff[i+1]-start[i]);
            change[i]=(i==1?cl(z,-.08,.08):z)-goal[i];
        }
        double frac=min(1.,.005/max(1e-10,mju_norm3(change)));
        constexpr double theta=M_PI/2.-.45;
        const double finalq[4]={0.,-std::sin(theta/2.),0.,std::cos(theta/2.)};
        for(int i=0;i<4;++i) quat[i]=start[i+3]+b*(finalq[i]-start[i+3]);
        mju_normalize4(quat);
        for(int i=0;i<4;++i)x[6+i]=quat[i];
        for(int i=0;i<3;++i){
            goal[i]+=frac*change[i];x[3+i]=goal[i];
            x[10+i]=s.v[3+i]*.2;x[13+i]=-r[6+i];
        }
        const auto& c=history[(elapsed+mem-1)%mem];
        for(int i=0;i<18;++i){
            int j=mapq[i];
            x[16+i]=(j<12?s.q[7+j]:d->qpos[7+j])-q0[i];
            x[34+i]=.05*(j<12?s.v[6+j]:d->qvel[6+j]);
            x[52+i]=4.*(c.a[i]-q0[i]);
        }
        x[70]=b;
        for(int i=0;i<3;++i)x[71+i]=tangent[i];
        x[74]=(elapsed-captured)*dt;
        x[75]=elapsed?(elapsed-previous)*dt:.020;
        x[76]=1.f;
    }
    Command submit(const float *a){
        const auto& prior=history[(elapsed+mem-1)%mem];
        Command c=prior;
        const double t=elapsed*dt,k=ramp(t),e=ramp(t/2.);
        const double length=cl((elapsed-previous)*dt,0.,.02),scale=length/.02;
        const double alpha=1.-std::pow(.10,scale);
        double factor=.032,desired[6]={};
        const auto& s=samples[sense%512];
        innovation=peak=0.;bool rev=false;
        for(int i=0;i<18;++i){
            int j=mapq[i];
            if(!std::isfinite(a[i])){trip=6;return prior;}
            double raw=cl(q0[i]+.25*a[i],limits[i*2],limits[i*2+1]);
            if(j<12){
                c.kp[i]=(1.-k)*kp[i]+k*160.;
                c.kd[i]=(1.-k)*kd[i]+k*5.;
                double anchor=init[i]+(entry[i]-init[i])*kp[i]/c.kp[i];
                anchor=cl(cl(anchor,entry[i]-.45,entry[i]+.45),limits[i*2],limits[i*2+1]);
                double delta=(1.-k)*anchor+k*raw-prior.a[i];
                innovation=max(innovation,abs(delta));peak=max(peak,abs(s.v[j+6]));
                if(delta*last_change[i]<0 && abs(last_change[i])>=.09 && abs(delta)>=.39)rev=true;
                last_change[i]=cl(alpha*delta,-.19*scale,.19*scale);
                c.a[i]+=last_change[i];
            }else{
                double dr=raw-preview[j-12]*(1.-e)-prior.a[i];
                double pending=(prior.a[i]-entry[i])-(d->qpos[j+7]-init[i]);
                double room=max(0.,.08-max(0.,(dr>0?1.:dr<0?-1.:0.)*pending));
                factor=min(factor,min(.5*length,room)/max(abs(dr),1e-10));
                desired[j-12]=dr;
            }
        }
        if(innovation>=.66)trip=1;
        if(peak>=9.5)trip=2;
        if(rev || (innovation>=.39 && peak>=5.8)){
            if(elapsed-event<=90)trip=3;
            event=elapsed;
        }
        for(int j=0;j<6;++j)c.a[arm[j]]+=factor*desired[j];
        armfactor=factor;
        return c;
    }
    void physics(const Command& cmd){
        history[elapsed%mem]=cmd;
        const auto& legs=history[(elapsed+mem-delay)%mem];
        const auto& arms=history[(elapsed+mem-armdelay)%mem];
        for(int j=0;j<6;++j){
            in[j]=arms.a[arm[j]];in[6+j]=d->qpos[19+j];in[12+j]=d->actuator_force[12+j];
        }
        advance(state,in,dt);
        for(int j=0;j<6;++j) d->ctrl[12+j]=state[j]+bias[j]+.12*state[j+6];
        for(int i=0;i<18;++i){
            int j=mapq[i];
            if(j<12)d->ctrl[j]=legs.kp[i]*(legs.a[i]-d->qpos[7+j])-legs.kd[i]*d->qvel[6+j];
        }
        mj_step(m,d);
        ++elapsed;
        record();
        double axis=abs(d->geom_xmat[9*tube+8]);
        double clearance=d->geom_xpos[3*tube+2]-m->geom_size[tube*3+1]*axis-
                           m->geom_size[tube*3]*std::sqrt(max(0.,1.-axis*axis));
        gap=min(gap,clearance);
        if(gap<=0.) trip=4;
        if(d->qpos[2]<.35 || d->qpos[2]>.7 || !std::isfinite(clearance)) trip=5;
    }
    void step(const float* a,const float* ext,float* obs,float* y){
        if(trip){y[0]=trip;return;}
        Command cmd=submit(a);
        previous=elapsed;
        int nt=int(ext[0]);
        gap=1.;
        for(int k=0;k<nt && !trip;++k) physics(cmd);
        sense=max(elapsed-48,min(elapsed,elapsed-int(ext[1])));
        sense=max(0,sense);
        observe(obs,ext+2);
        auto p=d->qpos; auto v=d->qvel;
        double r[9];mju_quat2Mat(r,p+3);
        double f=std::atan2(r[3],r[0]);
        auto tcp3=d->site_xpos+3*tcp;
        y[0]=trip;y[1]=elapsed*dt;y[2]=innovation;y[3]=peak;y[4]=gap;y[5]=armfactor;
        y[6]=p[0];y[7]=p[1];y[8]=p[2];y[9]=f;y[10]=r[6];y[11]=r[7];
        y[12]=p[1]-curve(p[0]);y[13]=tcp3[1]-curve(tcp3[0]);
        y[14]=tcp3[0];y[15]=tcp3[1];y[16]=tcp3[2];
        y[17]=std::cos(f)*v[0]+std::sin(f)*v[1];y[18]=std::cos(f)*v[1]-std::sin(f)*v[0];
        y[19]=v[5];y[20]=v[2];y[21]=v[3];y[22]=v[4];
        for(int k=0;k<4;++k)y[23+k]=d->geom_xpos[3*feet[k]+2]-.032;
        y[27]=coeff[0];y[28]=coeff[2];y[29]=coeff[3];
        y[30]=std::atan2(curve(p[0]+.05)-curve(p[0]-.05),.10)-f;
        y[31]=previous*dt;
        // These four values are for loss and evaluation only.
        double vel[6];
        mj_objectVelocity(m,d,mjOBJ_SITE,tcp,vel,0);
        double tangent_gt=std::atan2(curve(tcp3[0]+.015)-curve(tcp3[0]-.015),.030);
        y[32]=vel[3]*std::cos(tangent_gt)+vel[4]*std::sin(tangent_gt);
        y[33]=r[0]*(tcp3[0]-p[0])+r[3]*(tcp3[1]-p[1])+r[6]*(tcp3[2]-p[2]);
        y[34]=tangent_gt;
        y[35]=vel[5];
    }
};
}
extern "C" Env* create_env(int n){return new Env[n];}
extern "C" void delete_env(Env* b){delete[] b;}
// Verification only, to compare the exact submitted command with the Python rig.
extern "C" void submitted(Env* b,int index,double* p){
    const auto& e=b[index];
    const auto& c=e.history[(e.elapsed+mem-1)%mem];
    std::copy_n(c.a,18,p); std::copy_n(c.kp,18,p+18); std::copy_n(c.kd,18,p+36);
}
extern "C" void initialize(Env* b,int n,int threads,mjModel** m,mjData** d,int width,
                            const double* params,float* observation){
#pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;++i){
        Env& e=b[i];
        e.initState(m[i],d[i],params+i*width);
        e.observe(observation+channels*i,nullptr);
    }
}
extern "C" void simulate(Env* b,int n,int threads,const float* a,const float* ex,float* obs,float* measured){
#pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;++i)b[i].step(a+i*18,ex+i*6,obs+i*channels,measured+i*fields);
}
