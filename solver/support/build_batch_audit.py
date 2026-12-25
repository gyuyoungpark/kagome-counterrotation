"""Build a floor_audit variant that routes one pass to several hash buckets."""

from pathlib import Path
import json
import subprocess
import tempfile


FLOOR = (Path(__file__).resolve().parents[1] / "bulk_N48_N60_20261205" / "complete_floor")
source = (FLOOR / "floor_audit.cpp").read_text()


def replace_once(before, after):
    global source
    assert source.count(before) == 1, before
    source = source.replace(before, after, 1)


replace_once(
    "    std::unordered_map<Key,C,Hash> partial;",
    "    std::vector<std::unordered_map<Key,C,Hash>> partial;",
)
replace_once(
    "    AuditPart():sketch(3*(1<<19)){}",
    "",
)
replace_once(
    "const std::string& out,bool estimate,size_t select=0",
    "const std::vector<std::string>& outputs,bool estimate,size_t select",
)
replace_once(
    "    std::vector<AuditPart> jobs(threads);",
    """    if(outputs.empty() || bucket<0 || bucket+outputs.size()>size_t(buckets))
        throw std::runtime_error("Invalid bucket range");
    std::vector<AuditPart> jobs(threads);
    for(auto& job:jobs){
        job.partial.resize(outputs.size());
        if(estimate)job.sketch.resize(3*width);
    }""",
)
replace_once(
    "        r.partial.reserve((hi-lo)/16+200);",
    "        for(auto& part:r.partial)part.reserve((hi-lo)/16+200);",
)
replace_once(
    """                if(b.find(key)>=0)return;
                U hash=Hash()(key);
                C z=coeff*psi;
                if(hash%U(buckets)==U(bucket))r.partial[key]+=z;""",
    """                U hash=Hash()(key);
                const size_t part=hash%U(buckets)-U(bucket);
                if(!estimate && part>=outputs.size())return;
                if(b.find(key)>=0)return;
                C z=coeff*psi;
                if(part<outputs.size())r.partial[part][key]+=z;""",
)
replace_once(
    """        for(auto& v:jobs[t].partial)first.partial[v.first]+=v.second;
        jobs[t].partial.clear();
""",
    "",
)
replace_once(
    "    double subtotal=0;for(const auto& v:first.partial)subtotal+=std::norm(v.second);",
    """    #pragma omp parallel for schedule(dynamic,1) num_threads(4)
    for(size_t p=0;p<outputs.size();p++){
    auto& part=first.partial[p];
    for(int t=1;t<threads;t++){
        auto& other=jobs[t].partial[p];
        for(const auto& v:other)part[v.first]+=v.second;
        other.clear();
    }
    const auto& out=outputs[p];
    double subtotal=0;for(const auto& v:part)subtotal+=std::norm(v.second);""",
)
replace_once("for(const auto& row:first.partial)", "for(const auto& row:part)")
replace_once('<<bucket<<",', '<<(bucket+p)<<",')
replace_once("<<first.partial.size()", "<<part.size()")
replace_once('    if(estimate)f<<",\\\"sketch_norms\\\":[";', '    if(estimate && p==0)f<<",\\\"sketch_norms\\\":[";')
replace_once("    if(estimate)for(int k=0;k<3;k++){\n        double z=0;", "    if(estimate && p==0)for(int k=0;k<3;k++){\n        double z=0;")
replace_once('    if(estimate)f<<"]";', '    if(estimate && p==0)f<<"]";')
replace_once('    f<<"}\\n";', '    f<<"}\\n";\n    }')
replace_once(
    """        if(argc<15||argc>17)throw std::runtime_error("Wrong floor audit argument count");""",
    """        if(argc<17)throw std::runtime_error("Wrong floor audit argument count");
        std::vector<std::string> outputs{argv[14]};
        for(int i=17;i<argc;i++)outputs.push_back(argv[i]);""",
)
replace_once(
    """std::stoi(argv[13]),argv[14],argc==15||std::stoi(argv[15])!=0,
                 argc==17?std::stoull(argv[16]):0);""",
    """std::stoi(argv[13]),outputs,
                 std::stoi(argv[15])!=0 && (std::stod(argv[12])!=0 || std::stoull(argv[16])!=0),
                 std::stoull(argv[16]));""",
)
replace_once(
    "    std::vector<AuditPart> jobs(threads);",
    """    constexpr size_t shards=4;
    const auto groups=outputs.size()*shards;
    std::vector<AuditPart> jobs(threads);""",
)
replace_once("job.partial.resize(outputs.size());", "job.partial.resize(groups);")
replace_once("part.reserve((hi-lo)/16+200);", "part.reserve((hi-lo)/(16*shards)+200);")
replace_once(
    "                if(part<outputs.size())r.partial[part][key]+=z;",
    "                if(part<outputs.size())r.partial[part*shards+((hash>>32)&(shards-1))][key]+=z;",
)
begin = source.index("    #pragma omp parallel for schedule(dynamic,1) num_threads(4)")
end = source.index("    std::ofstream f(out);", begin)
source = source[:begin] + """    using Score=std::pair<double,Key>;
    const auto better=[](const Score& a,const Score& b){
        if(a.first!=b.first)return a.first>b.first;
        return a.second<b.second;
    };
    struct Merged {
        double norm2=0;
        size_t count=0;
        std::vector<Score> top;
    };
    std::vector<Merged> merged(groups);
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
    for(size_t i=0;i<groups;i++){
        auto& part=first.partial[i];
        for(int t=1;t<threads;t++){
            auto& other=jobs[t].partial[i];
            for(const auto& v:other)part[v.first]+=v.second;
            other.clear();
        }
        auto& result=merged[i];
        result.count=part.size();
        std::priority_queue<Score,std::vector<Score>,decltype(better)> best(better);
        for(const auto& row:part){
            const double z=std::norm(row.second);
            result.norm2+=z;
            if(!select || !z)continue;
            const Score score{z,row.first};
            if(best.size()<select)best.push(score);
            else if(better(score,best.top())){best.pop();best.push(score);}
        }
        result.top.reserve(best.size());
        while(!best.empty()){result.top.push_back(best.top());best.pop();}
        part.clear();
    }
    const double remainder=b.g.bonds.size()*(.5*std::sqrt(first.dropped_floor)+4*std::sqrt(first.dropped_above));
    const double inv=1/std::sqrt(norm2);
    for(size_t p=0;p<outputs.size();p++){
    const auto& out=outputs[p];
    double subtotal=0;
    size_t coordinates=0;
    std::vector<Score> strongest;
    for(size_t shard=0;shard<shards;shard++){
        const auto& group=merged[p*shards+shard];
        subtotal+=group.norm2;
        coordinates+=group.count;
        strongest.insert(strongest.end(),group.top.begin(),group.top.end());
    }
    const double lower=std::max(0.,std::sqrt(subtotal)-remainder)*inv;
    if(select){
        if(strongest.size()>select){
            std::nth_element(strongest.begin(),strongest.begin()+select,strongest.end(),better);
            strongest.resize(select);
        }
        std::vector<Key> pick;
        pick.reserve(strongest.size());
        for(const auto& item:strongest)pick.push_back(item.second);
        std::sort(pick.begin(),pick.end());
        save(out+".next",pick);
    }
""" + source[end:]
replace_once("<<part.size()", "<<coordinates")

replace_once(
    """void external(const FlatBasis& b,const std::vector<std::complex<float>>& input,
              int count,int which,int floor,int buckets,int bucket,double threshold,""",
    """std::vector<std::complex<float>> load_vector_column(const std::string& path,
                                                       size_t rows,int count,int which){
    if(count<=0 || which<0 || which>=count)
        throw std::runtime_error("Invalid vector column");
    using Entry=std::complex<float>;
    const size_t stride=size_t(count);
    const size_t row_bytes=stride*sizeof(Entry);
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    if(!file || file.tellg()<0)
        throw std::runtime_error("Cannot read "+path);
    const auto bytes=size_t(file.tellg());
    if(bytes%row_bytes || bytes/row_bytes!=rows)
        throw std::runtime_error("Invalid vector dimensions in "+path);
    file.seekg(0);
    std::vector<Entry> vector(rows);
    const size_t chunk_rows=std::max(size_t(1),size_t(1<<18)/stride);
    std::vector<Entry> chunk(chunk_rows*stride);
    for(size_t start=0;start<rows;start+=chunk_rows){
        const size_t length=std::min(chunk_rows,rows-start);
        if(!file.read(reinterpret_cast<char*>(chunk.data()),length*row_bytes))
            throw std::runtime_error("Short read "+path);
        for(size_t i=0;i<length;i++)vector[start+i]=chunk[i*stride+size_t(which)];
    }
    return vector;
}

void external(const FlatBasis& b,const std::vector<std::complex<float>>& input,
              int floor,int buckets,int bucket,double threshold,""",
)
replace_once(
    "if(input.size()!=b.keys.size()*size_t(count)||which<0||which>=count)",
    "if(input.size()!=b.keys.size())",
)
replace_once("C(input[a*count+which])", "C(input[a])")
replace_once("C psi(input[a*count+which]);", "C psi(input[a]);")
replace_once(
    """        external(FlatBasis(g,argv[5]),load<std::complex<float>>(argv[6]),std::stoi(argv[7]),std::stoi(argv[8]),
                 std::stoi(argv[9]),std::stoi(argv[10]),std::stoi(argv[11]),std::stod(argv[12]),""",
    """        const FlatBasis basis(g,argv[5]);
        const auto vector=load_vector_column(argv[6],basis.keys.size(),std::stoi(argv[7]),std::stoi(argv[8]));
        external(basis,vector,std::stoi(argv[9]),std::stoi(argv[10]),std::stoi(argv[11]),std::stod(argv[12]),""",
)

path = FLOOR / "floor_audit_batch.cpp"
path.write_text(source)
executable = FLOOR / "floor_audit_batch.next"
subprocess.run(["c++", "-O3", "-march=native", "-std=c++17", "-pthread", "-fopenmp", path, "-o", executable], check=True)

with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    rep = p / "response.rep"
    v = p / "response.v"
    subprocess.run([FLOOR / "packed", "seed", "4", "1", "2", "1", "1", "5", rep], check=True)
    import numpy as np

    rng = np.random.default_rng(132)
    n = rep.stat().st_size // 16
    shape = (n, 3)
    (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64).tofile(v)
    common = [4, 1, 2, 1, rep, v, 3, 2, 5, 4]
    for threshold in (0, .15):
        for estimate in (False, True):
            paths = [p / f"batch_{b}.json" for b in range(4)]
            subprocess.run(
                list(map(str, [executable, *common, 0, threshold, 2, paths[0], int(estimate), 16, *paths[1:]])),
                check=True,
            )
            for bucket, output in enumerate(paths):
                standard = p / "standard.json"
                subprocess.run(
                    list(map(str, [FLOOR / "floor_audit", *common, bucket, threshold, 2, standard, int(estimate and bucket == 0), 16])),
                    check=True,
                )
                a, b = [json.loads(item.read_text()) for item in (output, standard)]
                assert a.keys() == b.keys()
                for key in a:
                    np.testing.assert_allclose(a[key], b[key], atol=2e-14, rtol=1e-13)
                assert Path(str(output) + ".next").read_bytes() == Path(str(standard) + ".next").read_bytes()
            print(f"Four buckets match serial results and selected keys, threshold={threshold}, sketch={estimate}")
    paths = [p / f"exact_{b}.json" for b in range(4)]
    subprocess.run(
        list(map(str, [executable, *common, 0, 0, 2, paths[0], 1, 0, *paths[1:]])),
        check=True,
    )
    for bucket, output in enumerate(paths):
        standard = p / "exact_standard.json"
        subprocess.run(
            list(map(str, [FLOOR / "floor_audit", *common, bucket, 0, 2, standard, 0])),
            check=True,
        )
        a, b = [json.loads(item.read_text()) for item in (output, standard)]
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_allclose(a[key], b[key], atol=2e-14, rtol=1e-13)
    print("Zero-threshold exact audit agrees with the reference without sketches")
executable.replace(FLOOR / "floor_audit_batch")
