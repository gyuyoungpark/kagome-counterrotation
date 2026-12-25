// Memory-bounded audit optimized for complete lower spin-flip sectors.
#define main ordinary_backend_main
#include "../backend.cpp"
#undef main
#include <thread>
#include "flat_basis.hpp"

struct AuditPart {
    std::unordered_map<Key,C,Hash> partial;
    std::vector<C> sketch;
    double dropped_floor=0,dropped_above=0;
    AuditPart():sketch(3*(1<<19)){}
};

void external(const FlatBasis& b,const std::vector<std::complex<float>>& input,
              int count,int which,int floor,int buckets,int bucket,double threshold,
              int threads,const std::string& out,bool estimate,size_t select=0){
    if(input.size()!=b.keys.size()*size_t(count)||which<0||which>=count)
        throw std::runtime_error("Invalid vector dimensions");
    constexpr U width=1<<19;
    std::vector<AuditPart> jobs(threads);
    std::vector<std::thread> pool;
    double norm2=0;
    for(size_t a=0;a<b.keys.size();a++)norm2+=std::norm(C(input[a*count+which]));
    auto worker=[&](int t){
        auto& r=jobs[t];
        size_t lo=b.keys.size()*t/threads, hi=b.keys.size()*(t+1)/threads;
        r.partial.reserve((hi-lo)/16+200);
        for(size_t a=lo;a<hi;a++){
            int m=b.m[a];
            if(m+2<=floor)continue;
            C psi(input[a*count+which]);
            if(std::abs(psi)<=threshold){
                if(m==floor)r.dropped_floor+=std::norm(psi);
                else r.dropped_above+=std::norm(psi);
                continue;
            }
            auto keep=[&](Key key,C coeff){
                if(b.find(key)>=0)return;
                U hash=Hash()(key);
                C z=coeff*psi;
                if(hash%U(buckets)==U(bucket))r.partial[key]+=z;
                if(estimate)for(int k=0;k<3;k++){
                    U h=mix(hash+(k+1)*0x9e3779b97f4a7c15ULL);
                    r.sketch[k*width+(h&(width-1))]+=h>>63?-z:z;
                }
            };
            if(m==floor){
                // All other moves land in the complete lower sector.
                const Key key=b.keys[a];
                for(const auto& e:b.g.bonds){
                    U i=U(1)<<e.i,j=U(1)<<e.j;
                    if(key.two&(i|j))continue;
                    auto o=b.g.canon({key.occ|i|j,key.two|(key.occ&(i|j))});
                    if(!b.g.valid(o))continue;
                    keep(o.key,-.5*e.phase*std::sqrt(double(b.periods[a])/o.period)*b.g.phases[o.shift]);
                }
            }else column(b,a,0,0,2*b.g.n,keep);
        }
    };
    for(int t=1;t<threads;t++)pool.emplace_back(worker,t);
    worker(0);
    for(auto& t:pool)t.join();
    auto& first=jobs[0];
    for(int t=1;t<threads;t++){
        for(auto& v:jobs[t].partial)first.partial[v.first]+=v.second;
        jobs[t].partial.clear();
        first.dropped_floor+=jobs[t].dropped_floor;
        first.dropped_above+=jobs[t].dropped_above;
        for(size_t k=0;k<first.sketch.size();k++)first.sketch[k]+=jobs[t].sketch[k];
    }
    double subtotal=0;for(const auto& v:first.partial)subtotal+=std::norm(v.second);
    double remainder=b.g.bonds.size()*(.5*std::sqrt(first.dropped_floor)+4*std::sqrt(first.dropped_above));
    double inv=1/std::sqrt(norm2);
    double lower=std::max(0.,std::sqrt(subtotal)-remainder)*inv;
    if(select){
        using Score=std::pair<double,Key>;
        auto better=[](const Score& first,const Score& second){
            if(first.first!=second.first)return first.first>second.first;
            return first.second<second.second;
        };
        std::priority_queue<Score,std::vector<Score>,decltype(better)> best(better);
        for(const auto& row:first.partial){
            double z=std::norm(row.second);
            if(!z)continue;
            Score s{z,row.first};
            if(best.size()<select)best.push(s);
            else if(better(s,best.top())){best.pop();best.push(s);}
        }
        std::vector<Key> pick;
        while(!best.empty()){pick.push_back(best.top().second);best.pop();}
        std::sort(pick.begin(),pick.end());
        save(out+".next",pick);
    }
    std::ofstream f(out);
    f<<std::setprecision(16)<<"{\"sample_norm_raw\":"<<std::sqrt(subtotal)*inv
     <<",\"sample_norm_lower\":"<<lower
     <<",\"bucket\":"<<bucket<<",\"buckets\":"<<buckets<<",\"coordinate_count\":"<<first.partial.size()
     <<",\"dropped_vector_bound\":"<<remainder*inv;
    if(estimate)f<<",\"sketch_norms\":[";
    if(estimate)for(int k=0;k<3;k++){
        double z=0;
        for(U i=0;i<width;i++)z+=std::norm(first.sketch[k*width+i]);
        if(k)f<<",";
        f<<std::sqrt(z)*inv;
    }
    if(estimate)f<<"]";
    f<<"}\n";
}

int main(int argc,char** argv){
    try{
        if(argc<15||argc>17)throw std::runtime_error("Wrong floor audit argument count");
        Geometry g(std::stoi(argv[1]),std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]));
        external(FlatBasis(g,argv[5]),load<std::complex<float>>(argv[6]),std::stoi(argv[7]),std::stoi(argv[8]),
                 std::stoi(argv[9]),std::stoi(argv[10]),std::stoi(argv[11]),std::stod(argv[12]),
                 std::stoi(argv[13]),argv[14],argc==15||std::stoi(argv[15])!=0,
                 argc==17?std::stoull(argv[16]):0);
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
