"""Build an optional row-parallel packer that preserves the serial format."""

from pathlib import Path
import subprocess
import tempfile


ROOT = (Path(__file__).resolve().parents[1] / "bulk_N48_N60_20261205")
FLOOR = ROOT / "complete_floor"
old = (FLOOR / "packed.cpp").read_text()
old_start = old.index("    for(size_t i=0;i<n;i++){")
old_finish = old.index("        std::sort(col.begin()", old_start)
parallel_rows = """    constexpr size_t block_rows=4096;
    std::vector<std::vector<std::pair<int32_t,C>>> columns(block_rows);
    for(size_t base=0;base<n;base+=block_rows){
        const size_t count=std::min(block_rows,n-base);
        #pragma omp parallel for schedule(static) num_threads(8)
        for(size_t r=0;r<count;r++){
            const size_t i=base+r;
            auto& column_rows=columns[r];
            column_rows.clear();
            diagonal[i]=column(b,i,A,h,highest,[&](Key k,C v){
                const auto at=b.find(k);
                if(at>=0)column_rows.emplace_back(at,v);
            });
            std::sort(column_rows.begin(),column_rows.end(),
                      [](const auto& l,const auto& r){return l.first<r.first;});
        }
        for(size_t r=0;r<count;r++){
        const size_t i=base+r;
        const auto& col=columns[r];
"""
sort_finish = old.index("        starts[i+1]", old_finish)
new = old[:old_start] + parallel_rows + old[sort_finish:]
new = new.replace("    std::vector<std::pair<int32_t,C>> col;\n", "")
new = new.replace("    flush();\n    save(prefix", "    }\n    flush();\n    save(prefix")
source = FLOOR / "packed_parallel.cpp"
source.write_text(new)

binary = FLOOR / "packed_parallel"
serial = FLOOR / "packed_serial"
if not serial.exists():
    serial = FLOOR / "packed"
subprocess.run(
    ["c++", "-O3", "-march=native", "-std=c++17", "-pthread", "-fopenmp", source, "-o", binary],
    check=True,
)
with tempfile.TemporaryDirectory() as temp:
    directory = Path(temp)
    cases = [(4, 1, 2, 1, 1, 5), (16, 1, 10, 4, 1, 3), (20, 1, 6, 5, 1, 3)]
    for cells, l1, l2, k, parity, cap in cases:
        basis = directory / "basis"
        geometry = [str(v) for v in (cells, l1, l2, k)]
        subprocess.run([serial, "seed", *geometry, str(parity), str(cap), basis], check=True)
        for executable, prefix in [(serial, "serial"), (binary, "parallel")]:
            subprocess.run(
                [executable, "packed", *geometry, basis, "6", ".1", directory / prefix],
                check=True,
            )
        for suffix in (".pack", ".p", ".diag", ".values", ".m", ".bits"):
            assert (directory / ("serial" + suffix)).read_bytes() == (
                directory / ("parallel" + suffix)
            ).read_bytes(), (geometry, suffix)
        print(f"Identical packed data for {geometry}", flush=True)
