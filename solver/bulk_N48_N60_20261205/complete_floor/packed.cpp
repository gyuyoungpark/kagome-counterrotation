// Packed symmetric CSC gathers. Integer coordinates and coefficient codes
// share 32 bits. Each file is a sequence of native little-endian values.
#define main ordinary_backend_main
#include "../backend.cpp"
#undef main

#include <mutex>
#include <thread>

#include "flat_basis.hpp"

void packed(const FlatBasis& b,double A,double h,const std::string& prefix){
    size_t n=b.keys.size();
    int bits=1;while((uint64_t(1)<<bits)<n)bits++;
    const uint64_t code_limit=uint64_t(1)<<(32-bits);
    std::ofstream entries(prefix+".pack",std::ios::binary);
    if(!entries)throw std::runtime_error("Cannot open packed matrix");
    std::vector<uint64_t> starts(n+1);
    std::vector<double> diagonal(n);
    std::unordered_map<Key,uint32_t,Hash> dict;
    std::vector<C> coeff;
    std::vector<std::pair<int32_t,C>> col;
    std::vector<uint32_t> buf;buf.reserve(262144);
    int highest=*std::max_element(b.m.begin(),b.m.end());
    auto flush=[&](){
        if(!entries.write(reinterpret_cast<const char*>(buf.data()),buf.size()*4))
            throw std::runtime_error("Cannot write packed matrix");
        buf.clear();
    };
    for(size_t i=0;i<n;i++){
        col.clear();
        diagonal[i]=column(b,i,A,h,highest,[&](Key k,C v){
            const auto at=b.find(k);
            if(at>=0)col.emplace_back(at,v);
        });
        std::sort(col.begin(),col.end(),[](const auto& l,const auto& r){return l.first<r.first;});
        starts[i+1]=starts[i];
        for(size_t j=0;j<col.size();){
            uint32_t row=col[j].first;C z=0;
            do{z+=col[j++].second;}while(j<col.size() && uint32_t(col[j].first)==row);
            if(row==i){
                if(std::abs(z.imag())>1e-10)throw std::runtime_error("Diagonal is not real");
                diagonal[i]+=z.real();continue;
            }
            if(std::abs(z)<1e-14)continue;
            // Gather row i by conjugating column i to use contiguous output.
            int64_t xr=std::llround(z.real()*1e10),yi=std::llround(-z.imag()*1e10);
            Key key{static_cast<uint64_t>(xr),static_cast<uint64_t>(yi)};
            auto [it,added]=dict.emplace(key,coeff.size());
            if(added){
                if(coeff.size()>=code_limit)throw std::runtime_error("Coefficient table exceeds packed format");
                coeff.emplace_back(xr/1e10,yi/1e10);
            }
            buf.push_back(row|(it->second<<bits));starts[i+1]++;
        }
        if(buf.size()>230000)flush();
        if(i && i%1000000==0){
            std::cout<<"packed columns "<<i<<" / "<<n<<", entries "<<starts[i+1]<<std::endl;
        }
    }
    flush();
    save(prefix+".p",starts);save(prefix+".diag",diagonal);save(prefix+".values",coeff);
    save(prefix+".m",b.m);save(prefix+".bits",std::vector<int32_t>{bits});
    std::cout<<"packed "<<n<<" states "<<starts.back()<<" offdiagonal elements, "<<coeff.size()<<" coefficient types"<<std::endl;
}

template<class T>
void matvec(size_t n,int bits,const uint64_t* ptr,const uint32_t* words,
            const double* diagonal,const C* table,int types,const std::complex<T>* x,
            std::complex<T>* y,int threads) {
    threads=std::max(1,threads);
    const uint32_t mask=(uint32_t(1)<<bits)-1;
    std::vector<std::complex<T>> vals(table,table+types);
    auto worker=[&](int t){
        size_t lo=n*t/threads,hi=n*(t+1)/threads;
        for(size_t row=lo;row<hi;row++){
            auto value=T(diagonal[row])*x[row];
            for(uint64_t j=ptr[row];j<ptr[row+1];j++){
                auto packed_word=words[j];
                value+=vals[packed_word>>bits]*x[packed_word&mask];
            }
            y[row]=value;
        }
    };
    std::vector<std::thread> pool;
    for(int t=1;t<threads;t++)pool.emplace_back(worker,t);
    worker(0);
    for(auto& t:pool)t.join();
}
extern "C" void mv32(size_t n,int bits,const uint64_t* p,const uint32_t* w,const double* d,
                      const C* table,int types,const std::complex<float>* x,std::complex<float>* y,int t){
    matvec(n,bits,p,w,d,table,types,x,y,t);
}
extern "C" void mv64(size_t n,int bits,const uint64_t* p,const uint32_t* w,const double* d,
                      const C* table,int types,const C* x,C* y,int t){
    matvec(n,bits,p,w,d,table,types,x,y,t);
}

// Sources projected directly on the few Ritz vectors. This avoids keeping a
// dense N-by-six complex128 source block resident.
void compact_source(const FlatBasis& bg,const FlatBasis& be,const std::string& gp,
                    const std::string& ep,int nv,const std::string& op,int threads){
    const auto gv=load<std::complex<float>>(gp);
    const auto ev=load<std::complex<float>>(ep);
    if(gv.size()!=bg.keys.size() || ev.size()!=be.keys.size()*nv)
        throw std::runtime_error("Source vector size mismatch");
    threads=std::max(1,threads);
    std::vector<std::vector<C>> local(threads,std::vector<C>(nv*6));
    std::vector<C> bplus(be.keys.size());
    constexpr size_t shards=256;
    std::array<std::mutex,shards> guards;
    std::array<std::unordered_map<Key,C,Hash>,shards> missing;
    auto worker=[&](int thread){
        auto& amp=local[thread];
        for(size_t a=gv.size()*thread/threads;a<gv.size()*(thread+1)/threads;a++){
            if(gv[a]==std::complex<float>{})continue;
            auto v=bg.keys[a];
            for(int i=0;i<bg.g.n;i++){
                U bit=U(1)<<i;
                int d=!!(v.occ&bit)+!!(v.two&bit);
                for(int c=0;c<2;c++){
                    int delta=c==0?-1:1;
                    if(d+delta<0||d+delta>2)continue;
                    auto o=be.g.canon(flip(v,bit,delta,d));
                    if(!be.g.valid(o))continue;
                    C amplitude=C(gv[a])*std::sqrt(2.*bg.periods[a]/(be.g.cells*o.period))*
                              be.g.phases[o.shift]*std::conj(be.g.phases[i/3]);
                    const int ch=2*(i%3)+c;
                    auto found=be.find(o.key);
                    if(found<0){
                        if(ch==2){
                            size_t part=Hash()(o.key)%shards;
                            std::lock_guard<std::mutex> guard(guards[part]);
                            missing[part][o.key]+=amplitude;
                        }
                        continue;
                    }
                    size_t row=found;
                    if(ch==2){
                        std::lock_guard<std::mutex> guard(guards[row%shards]);
                        bplus[row]+=amplitude;
                    }
                    for(int t=0;t<nv;t++)amp[6*t+ch]+=std::conj(C(ev[row*nv+t]))*amplitude;
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for(int t=1;t<threads;t++)pool.emplace_back(worker,t);
    worker(0);
    for(auto& thread:pool)thread.join();
    auto& amp=local[0];
    for(int t=1;t<threads;t++)for(size_t j=0;j<amp.size();j++)amp[j]+=local[t][j];
    double norm=0;
    for(auto z:bplus)norm+=std::norm(z);
    for(const auto& shard:missing)for(const auto& z:shard)norm+=std::norm(z.second);
    save(op+".amp",amp);save(op+".norm",std::vector<double>{norm});
}

int main(int argc,char** argv){
    try{
        if(argc==10 && std::string(argv[1])=="packed"){
            Geometry g(std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]));
            packed(FlatBasis(g,argv[6]),std::stod(argv[7]),std::stod(argv[8]),argv[9]);return 0;
        }
        if((argc==12||argc==13) && std::string(argv[1])=="compact-source"){
            int nc=std::stoi(argv[2]),l1=std::stoi(argv[3]),l2=std::stoi(argv[4]),k=std::stoi(argv[5]);
            Geometry g0(nc,l1,l2,0),ge(nc,l1,l2,k);
            compact_source(FlatBasis(g0,argv[6]),FlatBasis(ge,argv[7]),argv[8],argv[9],
                           std::stoi(argv[10]),argv[11],argc==13?std::stoi(argv[12]):4);
            return 0;
        }
        return ordinary_backend_main(argc,argv);
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
