// The slot array stores a single uint32 index; input keys remain in one copy.
struct FlatBasis {
    const Geometry& g;
    std::vector<Key> keys;
    std::vector<uint8_t> periods,m;
    std::vector<uint32_t> slots;
    size_t mask;
    FlatBasis(const Geometry& geom,const std::string& path):
      g(geom),keys(load<Key>(path)),periods(keys.size()),m(keys.size()) {
        if(keys.size()>=2147483647ULL || keys.empty())throw std::runtime_error("Invalid basis size");
        size_t cap=2;while(cap*70/100<keys.size())cap*=2;
        slots.resize(cap);
        mask=cap-1;
        for(size_t i=0;i<keys.size();i++){
            auto o=g.canon(keys[i]);
            if(!(o.key==keys[i])||!g.valid(o)||keys[i].two&~keys[i].occ)
                throw std::runtime_error("Invalid translation key");
            m[i]=weight(keys[i]);periods[i]=o.period;
            size_t h=Hash()(keys[i])&mask;
            while(slots[h]){
                if(keys[slots[h]-1]==keys[i])throw std::runtime_error("Duplicate translation key");
                h=(h+1)&mask;
            }
            slots[h]=i+1;
        }
    }
    int32_t find(Key key) const {
        size_t h=Hash()(key)&mask;
        while(slots[h]){
            if(keys[slots[h]-1]==key)return slots[h]-1;
            h=(h+1)&mask;
        }
        return -1;
    }
};
