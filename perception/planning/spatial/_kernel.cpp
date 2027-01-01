// Public, normalized object coordinates only. Keep evaluator.py as the audit reference.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>
namespace py = pybind11;
using std::max;
using std::min;
using std::vector;
using std::exp;

namespace {
struct Object {
    int slot, kind;
    double x, y, r;
    double left = 0, right = 0, open = 0, pair = 0, ladder = 0;
};
struct Edge {
    int a, b;
    double score;
};
struct Settings {
    double w, board, h;
    vector<double> radii;
    int spawn, rays, length;
    double side, floor, scale, decay, threshold, tol;
    bool row, opposite;
};

int blockers(const vector<Object>& objects, int i, int j, double f, const Settings& c) {
    const Object &a = objects[i], &b = objects[j];
    double dx = (b.x-a.x)*f, dy = (b.y-a.y)*f;
    int n = min(a.x,a.x+dx)<a.r-c.tol || max(a.x,a.x+dx)>c.w-a.r+c.tol ||
            min(a.y,a.y+dy)<a.r-c.tol;
    double denom = max(1e-20, dx*dx + dy*dy);
    for(int m=0;m<(int)objects.size();++m) {
        if(m==i || m==j) continue;
        auto &o = objects[m];
        double x = o.x-a.x, y = o.y-a.y;
        double t = std::clamp((x*dx+y*dy)/denom,0.,1.);
        x -= t*dx;
        y -= t*dy;
        double limit = max(0.,a.r+o.r-c.tol);
        n += (x*x+y*y < limit*limit);
    }
    return n;
}

// Sort from the canonical reflected orientation only when there are matching ties.
vector<int> ranks(const vector<Object>& objects, double w) {
    using Key = std::tuple<int, double, double, int>;
    vector<Key> l,r;
    for(int i=0;i<(int)objects.size();++i) {
        auto &a=objects[i];
        auto x=std::nearbyint((a.x-w/2)*1e10), y=std::nearbyint(a.y*1e10);
        l.emplace_back(a.kind,y,x,i);
        r.emplace_back(a.kind,y,-x,i);
    }
    std::sort(l.begin(),l.end());
    std::sort(r.begin(),r.end());
    auto less=[](const Key& a, const Key& b){
        return std::tie(std::get<0>(a),std::get<1>(a),std::get<2>(a)) <
               std::tie(std::get<0>(b),std::get<1>(b),std::get<2>(b));
    };
    auto &order=std::lexicographical_compare(r.begin(),r.end(),l.begin(),l.end(),less)?r:l;
    vector<int> result(order.size());
    for(int i=0;i<(int)order.size();++i) result[std::get<3>(order[i])]=i;
    return result;
}

void compute(vector<Object>& obj, vector<double>& query, const Settings& c,
             float* global, float* per) {
    int n=(int)obj.size(), K=(int)c.radii.size();
    double top=0, largest=0, second=0;
    for(auto& a:obj) {
        top=max(top,a.y+a.r);
        double f=exp(-max(0.,a.y-a.r)/(c.floor*c.h));
        a.left=f*exp(-max(0.,a.x-a.r)/(c.side*c.w));
        a.right=f*exp(-max(0.,c.w-a.x-a.r)/(c.side*c.w));
        if(a.kind>=K-3) {
            second=max(second,min(largest,a.r));
            largest=max(largest,a.r);
        }
    }
    double corner=0, mass=0;
    for(auto &a:obj) {
        if(a.kind<K-3 || a.r<second) continue;
        if(!c.opposite) {
            corner+=a.r*a.r*max(a.left,a.right);
            mass+=a.r*a.r;
        } else {
            for(auto &b:obj)
                if(&a!=&b && b.kind>=K-3 && b.r>=second && max(a.r,b.r)==largest)
                    corner=max(corner,a.left*b.right);
        }
    }
    if(mass) corner/=mass;
    std::sort(query.begin(),query.end());
    query.erase(std::unique(query.begin(),query.end()),query.end());
    vector<int> hits(n), reachable(n);
    vector<double> y(n);
    double open=0;
    for(double q:query) {
        std::fill(hits.begin(),hits.end(),0);
        std::fill(reachable.begin(),reachable.end(),0);
        for(int m=0;m<c.rays;++m) {
            double x=q+(c.w-2*q)/(c.rays-1)*m, level=q;
            for(int i=0;i<n;++i) {
                auto& a=obj[i];
                double d=(q+a.r)*(q+a.r)-(a.x-x)*(a.x-x);
                if(d<=1e-12) { y[i]=-1; continue; }
                ++reachable[i];
                y[i]=a.y+std::sqrt(d);
                level=max(level,y[i]);
            }
            for(int i=0;i<n;++i) hits[i]+=y[i]>=level-1e-9;
            open+=std::clamp(1.-level/c.h,0.,1.)+(level<=0.75*c.h);
        }
        for(int i=0;i<n;++i) obj[i].open+=double(hits[i])/max(1,reachable[i])/query.size();
    }
    open/=2*c.rays*query.size();

    vector<Edge> pairs, ladder;
    for(int i=0;i<n;++i) for(int j=i+1;j<n;++j) {
        auto &a=obj[i], &b=obj[j];
        if(std::abs(a.kind-b.kind)>1) continue;
        double x=b.x-a.x, y0=b.y-a.y, d=std::sqrt(x*x+y0*y0);
        if(d<=1e-8) continue;
        double rad=a.r+b.r, gap=max(0.,d-rad), f=gap/d;
        int count=blockers(obj,i,j,f,c);
        if(count) count=min(count,blockers(obj,j,i,f,c));
        double denom=c.scale*max(1e-8,rad);
        double score=exp(-gap/denom)*exp(-c.decay*count)*(.5+.5*max(a.open,b.open));
        if(a.kind==b.kind) {
            a.pair=max(a.pair,score);
            b.pair=max(b.pair,score);
            pairs.push_back({i,j,c.row?score*exp(-std::abs(y0)/denom):score});
        } else if(score>=c.threshold) {
            ladder.push_back(a.kind<b.kind?Edge{i,j,score}:Edge{j,i,score});
        }
    }
    vector<int> rank;
    std::sort(pairs.begin(),pairs.end(),[&](const Edge& a,const Edge& b){
        double x=std::nearbyint(a.score*1e12), y0=std::nearbyint(b.score*1e12);
        if(x!=y0) return x>y0;
        if(rank.empty()) rank=ranks(obj,c.w);
        return std::minmax(rank[a.a],rank[a.b])<std::minmax(rank[b.a],rank[b.b]);
    });
    vector<char> taken(n);
    double match=0;
    for(auto &e:pairs) if(!taken[e.a] && !taken[e.b]) {
        taken[e.a]=taken[e.b]=1;
        match+=e.score;
    }
    vector<double> prev(n,1), next(n,0);
    double best=0;
    for(int m=1;m<=c.length && !ladder.empty();++m) {
        std::fill(next.begin(),next.end(),0.);
        for(auto &e:ladder) next[e.a]=max(next[e.a],e.score*prev[e.b]);
        if(m>=2) for(int i=0;i<n;++i) if(next[i]>0) {
            double value=double(m)/c.length*std::pow(next[i],1./m);
            obj[i].ladder=max(obj[i].ladder,value);
            best=max(best,value);
        }
        prev.swap(next);
    }
    int small=0;
    double trap=0;
    for(auto &a:obj) {
        double blocked=0;
        if(a.kind<=K-4) {
            ++small;
            bool l=false, r=false;
            for(auto &b:obj) {
                if(b.kind<a.kind+2 || std::abs(b.x-a.x)>b.r+2*a.r ||
                       std::abs(b.y-a.y)>b.r+a.r) continue;
                l|=b.x<a.x;
                r|=b.x>a.x;
            }
            if((l && r) || (l && c.w-a.x-a.r<=a.r) || (r && a.x-a.r<=a.r))
                blocked=(1.-a.open)*(1.-a.pair);
            trap+=blocked;
        }
        if(per) {
            auto p=per+9*a.slot;
            p[0]=float((a.x-a.r)/c.w);
            p[1]=float((c.w-a.x-a.r)/c.w);
            p[2]=float((a.y-a.r)/c.h);
            p[3]=float((c.h-a.y-a.r)/c.h);
            p[4]=float(max(a.left,a.right));
            p[5]=float(a.open);
            p[6]=float(a.pair);
            p[7]=float(blocked);
            p[8]=float(a.ladder);
        }
    }
    global[0]=float(corner);
    global[1]=float(2.*match/max(1,n));
    global[2]=float(best);
    global[3]=float(open);
    global[4]=float(1.-trap/max(1,small));
    global[5]=float(std::clamp(1.-top/c.h,0.,1.));
}

template<typename T> using Array=py::array_t<T,py::array::c_style | py::array::forcecast>;
py::tuple batch(Array<float> x, Array<bool> mask, Array<float> g,
                double w,double board,double h,const vector<double>& radii,int spawn,
                int rays,int length,double side,double floor,double scale,double decay,
                double threshold,double tol,bool row,bool opposite,bool details) {
    auto X=x.unchecked<3>();
    auto M=mask.unchecked<2>();
    auto G=g.unchecked<2>();
    int b=(int)X.shape(0), n=(int)X.shape(1), K=(int)radii.size();
    if(n<=0 || n>4096 || K<2 || spawn<1 || spawn>K || X.shape(2)!=K+4 ||
        M.shape(0)!=b || M.shape(1)!=n || G.shape(0)!=b || G.shape(1)!=2*spawn+3 ||
        !(w>0 && board>0 && h>0 && rays>=2 && rays<=2048 && length>=2 && length<=8 &&
          side>0 && floor>0 && scale>0 && decay>0 && tol>0 && threshold>0) ||
        !std::is_sorted(radii.begin(),radii.end()) ||
        !std::all_of(radii.begin(),radii.end(),[w](double r){return r>0 && r<=w/2;}))
        throw std::invalid_argument("invalid spatial inputs");
    Settings cfg{w,board,h,radii,spawn,rays,length,side,floor,scale,decay,threshold,tol,row,opposite};
    py::array_t<float> globals({b,6});
    py::array_t<float> objects({details?b:0,n,9});
    auto result=globals.mutable_data(), data=objects.mutable_data();
    {
        py::gil_scoped_release release;
        if(details) std::fill_n(data,objects.size(),0.f);
        vector<Object> obs;
        vector<double> q;
        for(int t=0;t<b;++t) {
            obs.clear(); q.assign(1,radii.front());
            for(int m=0;m<2;++m) {
                int count=0;
                for(int k=0;k<spawn;++k) {
                    float val=G(t,m*spawn+k);
                    if(val==0) continue;
                    if(val!=1 || ++count>1) throw std::invalid_argument("invalid public preview");
                    q.push_back(radii[k]);
                }
            }
            for(int i=0;i<n;++i) if(M(t,i)) {
                int kind=-1;
                for(int k=0;k<K;++k) {
                    float val=X(t,i,4+k);
                    if(val==0) continue;
                    if(val!=1 || kind>=0) throw std::invalid_argument("invalid public class");
                    kind=k;
                }
                double u=X(t,i,0)*w, v=X(t,i,1)*board;
                if(kind<0 || !(u>=0 && u<=w && v>=0 && v<=max(h,board)+2*radii.back()))
                    throw std::invalid_argument("invalid public coordinates");
                obs.push_back({i,kind,u,v,radii[kind]});
            }
            compute(obs,q,cfg,result+t*6,details?data+t*n*9:nullptr);
        }
    }
    return py::make_tuple(globals,objects);
}
} // namespace
PYBIND11_MODULE(_kernel,m) { m.def("batch",&batch); }
