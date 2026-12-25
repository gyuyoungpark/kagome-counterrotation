// Evaluate exact exterior coordinates selected from the largest outer-shell parents.
#define main ordinary_backend_main
#include "../backend.cpp"
#undef main

#include <thread>
#include "flat_basis.hpp"

struct KeyBlock {
    const Geometry& g;
    std::vector<Key> keys;
    std::vector<uint8_t> m, periods;
};

int main(int argc, char** argv) {
    try {
        if(argc!=14)throw std::runtime_error("Expected geometry, basis, vectors, columns, floor, budget, threads and output");
        Geometry g(std::stoi(argv[1]),std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]));
        FlatBasis b(g,argv[5]);
        auto v=load<std::complex<float>>(argv[6]);
        int columns=std::stoi(argv[7]),j1=std::stoi(argv[8]),j2=std::stoi(argv[9]);
        int floor=std::stoi(argv[10]),threads=std::stoi(argv[12]);
        size_t top=std::stoull(argv[11]);
        if(columns<2 || j1<0 || j2<0 || j1>=columns || j2>=columns || j1==j2 ||
           v.size()!=b.keys.size()*size_t(columns) || !top || threads<1)
            throw std::runtime_error("Invalid exterior probe settings");
        const std::array<int,2> indices={j1,j2};
        using Ranked=std::pair<double,size_t>;
        std::unordered_map<Key,bool,Hash> candidate;
        std::array<double,2> state_norm{};
        for(int pole=0;pole<2;pole++) {
            std::priority_queue<Ranked,std::vector<Ranked>,std::greater<Ranked>> best;
            for(size_t row=0;row<b.keys.size();row++) {
                double w=std::norm(C(v[row*columns+indices[pole]]));
                state_norm[pole]+=w;
                if(b.m[row]+2<=floor || w==0)continue;
                if(best.size()<top)best.emplace(w,row);
                else if(w>best.top().first){best.pop();best.emplace(w,row);}
            }
            while(!best.empty()) {
                size_t row=best.top().second;
                best.pop();
                column(b,row,0,0,2*g.n,[&](Key key,C){
                    if(b.find(key)<0)candidate.emplace(key,true);
                });
            }
        }
        KeyBlock external{g,{}, {}, {}};
        external.keys.reserve(candidate.size());
        for(const auto& item:candidate)external.keys.push_back(item.first);
        candidate.clear();
        std::sort(external.keys.begin(),external.keys.end());
        for(Key key:external.keys) {
            external.m.push_back(weight(key));
            external.periods.push_back(g.canon(key).period);
        }
        int max_weight=*std::max_element(b.m.begin(),b.m.end());
        std::vector<std::array<double,2>> partial(threads);
        auto worker=[&](int t) {
            size_t from=external.keys.size()*t/threads,to=external.keys.size()*(t+1)/threads;
            for(size_t row=from;row<to;row++) {
                std::array<C,2> r{};
                column(external,row,0,0,max_weight,[&](Key key,C coeff){
                    int32_t pos=b.find(key);
                    if(pos<0)return;
                    for(int pole=0;pole<2;pole++)
                        r[pole]+=std::conj(coeff)*C(v[size_t(pos)*columns+indices[pole]]);
                });
                for(int pole=0;pole<2;pole++)partial[t][pole]+=std::norm(r[pole]);
            }
        };
        std::vector<std::thread> pool;
        for(int t=1;t<threads;t++)pool.emplace_back(worker,t);
        worker(0);
        for(auto& thread:pool)thread.join();
        for(int t=1;t<threads;t++)for(int pole=0;pole<2;pole++)partial[0][pole]+=partial[t][pole];
        std::ofstream f(argv[13]);
        f<<std::setprecision(17)<<"{\"external_lower\":["
         <<std::sqrt(partial[0][0]/state_norm[0])<<", "<<std::sqrt(partial[0][1]/state_norm[1])
         <<"], \"coordinates\":"<<external.keys.size()<<", \"parents_per_pole\":"<<top<<"}\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<std::endl;
        return 1;
    }
}
