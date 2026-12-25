// Translation-reduced exact spin-1 matrix elements. Portable two-word state keys.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using U=uint64_t;
using C=std::complex<double>;
const double pi=std::acos(-1.);
U mix(U x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
struct Key {
    U occ=0, two=0;
    bool operator==(const Key& b) const {return occ==b.occ && two==b.two;}
    bool operator<(const Key& b) const {return occ<b.occ || (occ==b.occ && two<b.two);}
};
static_assert(sizeof(Key)==16 && sizeof(C)==16);
struct Hash {
    size_t operator()(Key k) const {return mix(k.occ+mix(k.two+3919));}
};
int pop(U x) {
    int n=0;
    while(x){x&=x-1;n++;}
    return n;
}
int weight(Key k){return pop(k.occ)+pop(k.two);}
template<class T> void save(const std::string& path,const std::vector<T>& v){
    std::ofstream s(path,std::ios::binary);
    if(!s || !s.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T)))
        throw std::runtime_error("Cannot write "+path);
}
template<class T> std::vector<T> load(const std::string& path){
    std::ifstream s(path,std::ios::binary|std::ios::ate);
    if(!s || s.tellg()<0 || size_t(s.tellg())%sizeof(T))throw std::runtime_error("Cannot read "+path);
    std::vector<T> v(size_t(s.tellg())/sizeof(T));
    s.seekg(0);
    if(!s.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(T)))throw std::runtime_error("Short read "+path);
    return v;
}
struct Orbit {Key key; int period,shift;};
struct Bond {int i,j; C phase;};
struct Geometry {
    int cells,n,k;
    U mask;
    std::vector<Bond> bonds;
    std::vector<C> phases;
    Geometry(int nc,int l1,int l2,int momentum):cells(nc),n(3*nc),k(momentum),phases(nc){
        if(n<3 || n>60 || k<0 || k>=cells)throw std::runtime_error("Invalid geometry");
        mask=(U(1)<<n)-1;
        const int a[]={0,0,0,0,1,1},b[]={1,1,2,2,2,2};
        const int dx[]={0,-1,0,0,0,1},dy[]={0,0,0,-1,0,-1},ph[]={0,0,1,1,2,2};
        for(int t=0;t<cells;t++){
            phases[t]=std::exp(C(0,-2*pi*k*t/cells));
            for(int j=0;j<6;j++){
                int neighbor=(t+l1*dx[j]+l2*dy[j]+100*cells)%cells;
                bonds.push_back({3*t+a[j],3*neighbor+b[j],std::exp(C(0,2*pi*ph[j]/3))});
            }
        }
    }
    Key rotate(Key key) const {
        return {((key.occ<<3)&mask)|(key.occ>>(n-3)),((key.two<<3)&mask)|(key.two>>(n-3))};
    }
    Orbit canon(Key key) const {
        Key best=key,x=key;int p=cells,rmin=0;
        for(int r=1;r<cells;r++){
            x=rotate(x);
            if(x==key){p=r;break;}
            if(x<best){best=x;rmin=r;}
        }
        return {best,p,(p-rmin)%p};
    }
    bool is_rep(Key key) const {
        Key x=key;
        for(int r=1;r<cells;r++){
            x=rotate(x);
            if(x==key)return (k*r)%cells==0;
            if(x<key)return false;
        }
        return true;
    }
    bool valid(const Orbit& o) const {return (k*o.period)%cells==0;}
};
void enumerate(const Geometry& g,int last,int remain,Key key,std::vector<Key>& keys){
    if(remain==0){
        if(g.is_rep(key))keys.push_back(key);
        return;
    }
    for(int i=last;i<g.n;i++){
        U site=U(1)<<i;
        enumerate(g,i+1,remain-1,{key.occ|site,key.two},keys);
        if(remain>=2)enumerate(g,i+1,remain-2,{key.occ|site,key.two|site},keys);
    }
}
struct Basis {
    const Geometry& g;
    std::vector<Key> keys;
    std::vector<uint8_t> periods,m;
    std::unordered_map<Key,int32_t,Hash> rows;
    Basis(const Geometry& geo,const std::string& path):g(geo),keys(load<Key>(path)),
      periods(keys.size()),m(keys.size()) {
        if(keys.size()>=2147483647ULL)throw std::runtime_error("Basis exceeds int32 sparse row limit");
        rows.reserve(keys.size()*1.16);
        for(size_t i=0;i<keys.size();i++){
            const auto o=g.canon(keys[i]);
            if(!(o.key==keys[i]) || !g.valid(o) || (keys[i].two&~keys[i].occ))
                throw std::runtime_error("Invalid representative");
            periods[i]=o.period;m[i]=weight(keys[i]);
            if(!rows.emplace(keys[i],i).second)throw std::runtime_error("Duplicate representative");
        }
    }
};
Key flip(Key s,U bit,int delta,int old){
    if(delta==1){if(old==0)s.occ|=bit;else s.two|=bit;}
    else {if(old==1)s.occ&=~bit;else s.two&=~bit;}
    return s;
}
template<class B,class Visit>
double column(const B& b,size_t index,double A,double h,int cap,Visit visit){
    const auto key=b.keys[index];const auto& g=b.g;
    double diag=(A+h)*b.m[index]-2*A*pop(key.two);
    for(const auto& bond:g.bonds){
        U i=U(1)<<bond.i,j=U(1)<<bond.j;
        int u=!!(key.occ&i)+!!(key.two&i),v=!!(key.occ&j)+!!(key.two&j);
        diag+=u+v-u*v;
        for(int type=0;type<4;type++){
            int a=(type==1||type==3)?-1:1, c=(type==0||type==3)?-1:1;
            if(u+a<0 || u+a>2 || v+c<0 || v+c>2 || b.m[index]+a+c>cap)continue;
            const auto orbit=g.canon(flip(flip(key,i,a,u),j,c,v));
            if(!g.valid(orbit))continue;
            const C f=type<2?C(-1.5):-.5*(type==2?bond.phase:std::conj(bond.phase));
            visit(orbit.key,f*std::sqrt(double(b.periods[index])/orbit.period)*g.phases[orbit.shift]);
        }
    }
    return diag;
}
void assemble(const Basis& b,double A,double h,const std::string& prefix) {
    std::ofstream rows(prefix+".rows",std::ios::binary),data(prefix+".data",std::ios::binary);
    if(!rows || !data)throw std::runtime_error("Output matrix unavailable");
    std::vector<int64_t> ptr(b.keys.size()+1);
    std::vector<std::pair<int32_t,C>> col;
    std::vector<int32_t> rr;std::vector<C> cc;
    rr.reserve(140000);cc.reserve(140000);
    auto flush=[&](){
        rows.write(reinterpret_cast<const char*>(rr.data()),rr.size()*sizeof(int32_t));
        data.write(reinterpret_cast<const char*>(cc.data()),cc.size()*sizeof(C));
        if(!rows||!data)throw std::runtime_error("Matrix write failed");
        rr.clear();cc.clear();
    };
    int cap=*std::max_element(b.m.begin(),b.m.end());
    for(size_t a=0;a<b.keys.size();a++){
        col.clear();
        const double diagonal=column(b,a,A,h,cap,[&](Key key,C v){
            auto it=b.rows.find(key);if(it!=b.rows.end())col.emplace_back(it->second,v);
        });
        col.emplace_back(a,diagonal);
        std::sort(col.begin(),col.end(),[](auto& l,auto& r){return l.first<r.first;});
        ptr[a+1]=ptr[a];
        for(size_t i=0;i<col.size();){
            int32_t r=col[i].first;C v=0;
            do{v+=col[i++].second;}while(i<col.size()&&col[i].first==r);
            if(std::abs(v)>1e-15){rr.push_back(r);cc.push_back(v);ptr[a+1]++;}
        }
        if(rr.size()>110000)flush();
    }
    flush();save(prefix+".ptr",ptr);save(prefix+".m",b.m);
    std::cout<<"assembled "<<b.keys.size()<<" states, "<<ptr.back()<<" entries\n";
}
void sources(const Basis& bg,const Basis& be,const std::vector<C>& g,const std::string& output){
    if(g.size()!=bg.keys.size())throw std::runtime_error("Ground vector mismatch");
    std::vector<C> B(6*be.keys.size());
    for(size_t a=0;a<bg.keys.size();a++){
        if(std::abs(g[a])==0)continue;
        auto x=bg.keys[a];
        for(int i=0;i<bg.g.n;i++){
            U bit=U(1)<<i;int d=!!(x.occ&bit)+!!(x.two&bit);
            for(int j=0;j<2;j++){
                int delta=j==0?-1:1;
                if(d+delta<0 || d+delta>2)continue;
                const auto o=be.g.canon(flip(x,bit,delta,d));
                auto it=be.rows.find(o.key);
                if(it==be.rows.end())continue;
                C factor=std::sqrt(2.*bg.periods[a]/(be.g.cells*o.period))*
                         be.g.phases[o.shift]*std::conj(be.g.phases[i/3]);
                B[6*it->second+2*(i%3)+j]+=g[a]*factor;
            }
        }
    }
    save(output,B);
}
void audit(const Basis& b,const std::vector<C>& v,int bucket,int buckets,int count,int max_flip,
           double threshold,bool estimate,int max_entries,const std::string& base){
    if(v.size()!=b.keys.size() || bucket<0 || bucket>=buckets)throw std::runtime_error("Invalid audit inputs");
    constexpr U width=1<<18;
    std::array<std::vector<C>,3> sketch;
    if(estimate)for(auto& x:sketch)x.resize(width);
    std::unordered_map<Key,C,Hash> residual;
    residual.reserve(std::min<size_t>(max_entries,b.keys.size()*3));
    double omitted=0;
    for(size_t a=0;a<v.size();a++){
        if(std::abs(v[a])<=threshold){omitted+=std::norm(v[a]);continue;}
        column(b,a,0,0,2*b.g.n,[&](Key key,C coeff){
            if(b.rows.find(key)!=b.rows.end())return;
            U h=Hash()(key);
            C z=v[a]*coeff;
            if(h%U(buckets)==U(bucket))residual[key]+=z;
            if(estimate)for(int s=0;s<3;s++){
                U u=mix(h+U(s+1)*0x9e3779b97f4a7c15ULL);
                sketch[s][u&(width-1)]+=u>>63?-z:z;
            }
        });
        if(residual.size()>size_t(max_entries))throw std::runtime_error("Bucket memory cap. Increase bucket count.");
    }
    using Ranked=std::pair<double,Key>;
    std::priority_queue<Ranked,std::vector<Ranked>,std::greater<Ranked>> best,highest;
    double sq=0.;
    for(auto& p:residual){
        double z=std::norm(p.second);sq+=z;
        if(count){
            const int m=weight(p.first);
            if(m<=max_flip){
                if(best.size()<size_t(count))best.emplace(z,p.first);
                else if(best.top().first<z){best.pop();best.emplace(z,p.first);}
            }
            if(m==max_flip){
                if(highest.size()<size_t(count))highest.emplace(z,p.first);
                else if(highest.top().first<z){highest.pop();highest.emplace(z,p.first);}
            }
        }
    }
    std::vector<Key> add;std::vector<double> scores;
    while(!best.empty()){add.push_back(best.top().second);scores.push_back(best.top().first);best.pop();}
    save(base+".next",add);save(base+".score",scores);
    add.clear();scores.clear();
    while(!highest.empty()){
        add.push_back(highest.top().second);scores.push_back(highest.top().first);highest.pop();
    }
    save(base+".top",add);save(base+".top_score",scores);
    std::ofstream output(base+".json");
    output<<std::setprecision(17)<<"{\"bucket\":"<<bucket<<",\"buckets\":"<<buckets
          <<",\"squared_norm\":"<<sq<<",\"external_keys\":"<<residual.size()
          <<",\"omitted_parent_bound\":"<<4*b.g.bonds.size()*std::sqrt(omitted);
    if(estimate){
        output<<",\"sketch_norms\":[";
        for(size_t i=0;i<sketch.size();i++){
            double r=0;for(C v:sketch[i])r+=std::norm(v);
            if(i) output<<",";
            output<<std::sqrt(r);
        }
        output<<"]";
    }
    output<<"}\n";
}
int main(int argc,char** argv){
    try{
        if(argc<7)throw std::runtime_error("Invalid arguments");
        std::string op=argv[1];
        const Geometry g(std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]));
        if(op=="seed"&&argc==9){
            std::vector<Key> states;
            for(int m=std::stoi(argv[6]);m<=std::stoi(argv[7]);m+=2)
                enumerate(g,0,m,{},states);
            std::sort(states.begin(),states.end());save(argv[8],states);
            std::cout<<"enumerated "<<states.size()<<" states\n";
        }else if(op=="matrix"&&argc==10){
            assemble(Basis(g,argv[6]),std::stod(argv[7]),std::stod(argv[8]),argv[9]);
        }else if(op=="source"&&argc==10){
            const Geometry g0(g.cells,std::stoi(argv[3]),std::stoi(argv[4]),0);
            sources(Basis(g0,argv[6]),Basis(g,argv[7]),load<C>(argv[8]),argv[9]);
        }else if(op=="audit"&&argc==16){
            audit(Basis(g,argv[6]),load<C>(argv[7]),std::stoi(argv[8]),std::stoi(argv[9]),
                  std::stoi(argv[10]),std::stoi(argv[11]),std::stod(argv[12]),
                  (std::string(argv[13])=="1"||std::string(argv[13])=="True"),std::stoi(argv[14]),argv[15]);
        }else if(op=="source-norm"&&argc==9){
            // Compute the complete six source norms, including missing response
            // representatives, using the ground retained vector.
            const Geometry g0(g.cells,std::stoi(argv[3]),std::stoi(argv[4]),0);
            const Basis bg(g0,argv[6]);auto gv=load<C>(argv[7]);
            std::array<std::unordered_map<Key,C,Hash>,6> z;
            for(size_t a=0;a<gv.size();a++)for(int i=0;i<g.n;i++){
                auto p=bg.keys[a];U site=U(1)<<i;int d=!!(p.occ&site)+!!(p.two&site);
                for(int j=0;j<2;j++){
                    int delta=j==0?-1:1;
                    if(d+delta<0||d+delta>2)continue;
                    auto o=g.canon(flip(p,site,delta,d));if(!g.valid(o))continue;
                    z[2*(i%3)+j][o.key]+=gv[a]*std::sqrt(2.*bg.periods[a]/(g.cells*o.period))
                                          *g.phases[o.shift]*std::conj(g.phases[i/3]);
                }
            }
            std::vector<double> norms(6,0.);
            for(int j=0;j<6;j++)for(auto& v:z[j])norms[j]+=std::norm(v.second);
            save(argv[8],norms);
        }else throw std::runtime_error("Unknown operation or argument count");
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
    return 0;
}
