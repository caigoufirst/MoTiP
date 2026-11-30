#include <array>
#include <cstdint>
#include <map>
#include <new>
#include <utility>
#include <vector>

using I = std::int64_t;
using Interval = std::pair<I,I>;
using Rect = std::array<I,4>;

// Exact integer counterpart of the original horizontal/vertical run sweep.
// Output order is sorted interval order for runs ending on the same scan row.
extern "C" I union_runs(const I* input, I n, I** output) noexcept {
    *output = nullptr;
    try {
        std::map<I,std::vector<std::pair<Interval,int>>> events;
        for (I i=0;i<n;++i) {
            const I* p=input+4*i;
            Interval interval{p[0],p[2]};
            events[p[1]].push_back({interval,1});
            events[p[3]].push_back({interval,-1});
        }
        std::map<Interval,I> active;
        std::map<Interval,Rect> previous;
        std::vector<Rect> out;
        for (auto row=events.begin();row!=events.end();++row) {
            const I y=row->first;
            for (const auto& event:row->second) {
                I& count=active[event.first];
                count+=event.second;
                if (count==0) active.erase(event.first);
            }
            std::vector<Interval> intervals;
            for (const auto& item:active) {
                if (item.second!=1) return -3;
                const Interval interval=item.first;
                if (!intervals.empty() && intervals.back().second==interval.first)
                    intervals.back().second=interval.second;
                else intervals.push_back(interval);
            }
            auto next=row; ++next;
            const I end=next==events.end()?y:next->first;
            std::map<Interval,Rect> current;
            for (const Interval& interval:intervals) {
                auto old=previous.find(interval);
                const I start=old==previous.end()?y:old->second[1];
                current.emplace(interval,Rect{interval.first,start,interval.second,end});
                if (old!=previous.end()) previous.erase(old);
            }
            for (const auto& item:previous) out.push_back(item.second);
            previous=std::move(current);
        }
        for (const auto& item:previous) out.push_back(item.second);
        if (out.empty()) return 0;
        I* data=new I[out.size()*4];
        for (std::size_t i=0;i<out.size();++i)
            for (int j=0;j<4;++j) data[4*i+j]=out[i][j];
        *output=data;
        return static_cast<I>(out.size());
    } catch (...) { return -2; }
}

extern "C" void free_union_runs(I* output) noexcept { delete[] output; }
