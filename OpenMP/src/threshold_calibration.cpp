#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <omp.h>

#include "Sphere.h"
#include "SceneGenerator.h"
#include "SceneFeatures.h"
#include "AdaptiveSelector.h"
#include "Collision.h"
#include "WorkloadStats.h"
#include "BruteForce_OMP.h"
#include "UniformGrid_OMP.h"
#include "SpatialHash_OMP.h"
#include "SweepAndPrune_OMP.h"

using Pair = std::pair<int,int>;

static const float CELL_SIZE = 16.0f;
static const float SPACE_SIZE = 100.0f;
static const int SIZES[] = {1000,1250,1500,1750,2000,4000,4500,5000,5500,8000,9000,10000,11000};
static const int THREADS[] = {1,2,4,8,16};
static const unsigned SEEDS[] = {17, 41}; // two deterministic independent scene seeds
static const int REPEATS = 2;             // one warm-up + three timed samples per configuration

static const char* sceneName(SceneType t) {
    switch(t) {
        case SceneType::UNIFORM: return "UNIFORM";
        case SceneType::CLUSTERED: return "CLUSTERED";
        case SceneType::SPARSE: return "SPARSE";
    }
    return "UNKNOWN";
}
static const char* algoName(int a) {
    switch(a) {
        case 0: return "BRUTE_FORCE";
        case 1: return "UNIFORM_GRID";
        case 2: return "SPATIAL_HASH";
        default: return "SWEEP_AND_PRUNE";
    }
}
static std::string csv(const std::string& s) {
    std::string o="\"";
    for(char c:s) { if(c=='"') o+="\"\""; else o+=c; }
    return o+"\"";
}
static double mean(const std::vector<double>& v) {
    if(v.empty()) return 0;
    return std::accumulate(v.begin(),v.end(),0.0)/v.size();
}
static double sd(const std::vector<double>& v) {
    if(v.size()<2) return 0;
    double m=mean(v), sum=0;
    for(double x:v) sum+=(x-m)*(x-m);
    return std::sqrt(sum/(v.size()-1));
}
static std::vector<Pair> runAlgo(int a, const std::vector<Sphere>& s, float cell) {
    if(a==0) return bruteForceCollisionDetectionOMP(s);
    if(a==1) return uniformGridCollisionDetectionOMP(s,cell);
    if(a==2) return spatialHashCollisionDetectionOMP(s,cell);
    return sweepAndPruneCollisionDetectionOMP(s);
}
static double timedRun(int a, const std::vector<Sphere>& s, int threads,
                       std::vector<Pair>& pairs) {
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    auto t0=std::chrono::steady_clock::now();
    pairs=runAlgo(a,s,CELL_SIZE);
    auto t1=std::chrono::steady_clock::now();
    return std::chrono::duration<double,std::milli>(t1-t0).count();
}
struct Record {
    int n, seed, threads, algo;
    std::string dist;
    double density, cv, avgOcc;
    double avgMs, sdMs;
    long long collisions;
    bool correct;
};
static int selectRule(double density, double cv, int n,
                      double densityCut, double cvCut,
                      int smallCountCut=1500,
                      int largeCountCut=5000,
                      int sparseLargeCut=10000) {
    if(n>=sparseLargeCut && density<densityCut) return 2;
    if(n<smallCountCut) return 3;
    if(density<densityCut) return 3;
    if(cv>cvCut) return 3;
    if(n>=largeCountCut) return 2;
    return 1;
}
int main(int argc,char** argv) {
    int repeats=REPEATS;
    if(argc>1) repeats=std::max(1,std::atoi(argv[1]));
    std::ofstream raw("threshold_raw_results.csv");
    std::ofstream scenes("threshold_scene_features.csv");
    std::ofstream summary("threshold_summary.csv");
    std::ofstream sweep("threshold_sweep.csv");
    if(!raw||!scenes||!summary||!sweep) {
        std::cerr<<"Could not create CSV output files in current directory.\n";
        return 2;
    }
    raw<<"distribution,object_count,seed,spatial_density,avg_cell_occupancy,occupancy_cv,algorithm,threads,repeat,elapsed_ms,collision_count,correct_vs_reference\n";
    scenes<<"distribution,object_count,seed,bounding_box_volume,spatial_density,avg_cell_occupancy,max_cell_occupancy,occupancy_variance,occupancy_cv\n";
    summary<<"distribution,object_count,seed,spatial_density,occupancy_cv,algorithm,threads,mean_ms,sd_ms,collision_count,correct_vs_reference\n";
    sweep<<"sweep_type,threshold,cv_threshold,scenes,evaluated,exact_match_percent,mean_runtime_regret,median_runtime_regret\n";

    const SceneType dists[]={SceneType::UNIFORM,SceneType::CLUSTERED,SceneType::SPARSE};
    std::vector<Record> records;
    long long sceneCount=0;

    for(SceneType dist:dists) for(int n:SIZES) for(unsigned seed:SEEDS) {
        auto spheres=generateScene(n,SPACE_SIZE,seed,dist);
        SceneFeatures f=calculateSceneFeatures(spheres,CELL_SIZE);
        scenes<<sceneName(dist)<<","<<n<<","<<seed<<","<<f.boundingBoxVolume<<","<<f.spatialDensity<<","
              <<f.averageCellOccupancy<<","<<f.maximumCellOccupancy<<","<<f.occupancyVariance<<","
              <<f.occupancyCoefficientOfVariation<<"\n";

        // Use the exact collision pair output from the first tested algorithm as the
        // within-scene reference, then verify every other algorithm against it.
        // Brute force is included up to 2,000 objects to limit quadratic runtime.
        std::vector<int> algos = (n<=2000) ? std::vector<int>{0,1,2,3}
                                          : std::vector<int>{1,2,3};
        std::vector<Pair> reference;
        bool haveReference=false;

        for(int a:algos) {
            for(int th:THREADS) {
                omp_set_dynamic(0);
                omp_set_num_threads(th);
                std::vector<Pair> out;
                // Untimed warm-up.
                out=runAlgo(a,spheres,CELL_SIZE);
                std::sort(out.begin(),out.end());
                if(!haveReference) { reference=out; haveReference=true; }
                bool correct=(out==reference);
                std::vector<double> times;
                for(int r=1;r<=repeats;r++) {
                    double ms=timedRun(a,spheres,th,out);
                    std::sort(out.begin(),out.end());
                    correct = correct && (out==reference);
                    times.push_back(ms);
                    raw<<sceneName(dist)<<","<<n<<","<<seed<<","<<f.spatialDensity<<","
                       <<f.averageCellOccupancy<<","<<f.occupancyCoefficientOfVariation<<","
                       <<algoName(a)<<","<<th<<","<<r<<","<<ms<<","<<out.size()<<","
                       <<(correct?1:0)<<"\n";
                }
                Record rec{n,(int)seed,th,a,sceneName(dist),f.spatialDensity,
                           f.occupancyCoefficientOfVariation,f.averageCellOccupancy,
                           mean(times),sd(times),(long long)out.size(),correct};
                records.push_back(rec);
                summary<<sceneName(dist)<<","<<n<<","<<seed<<","<<f.spatialDensity<<","<<f.occupancyCoefficientOfVariation<<","
                       <<algoName(a)<<","<<th<<","<<rec.avgMs<<","<<rec.sdMs<<","<<rec.collisions<<","<<(correct?1:0)<<"\n";
            }
        }
        ++sceneCount;
        std::cout<<"\rCompleted scene "<<sceneCount<<" / "<<(3*13*2)<<"  "
                 <<sceneName(dist)<<" N="<<n<<" seed="<<seed<<std::flush;
    }
    std::cout<<"\nBenchmark timing complete. Running threshold sweeps...\n";

    // Each scene/thread group: choose the measured fastest algorithm at 1 thread.
    // Sweep the density and CV cutoffs used by the algorithm-selection rules.
    const double densityCuts[]={0.0001,0.0002,0.0003,0.0004,0.0005,0.0006,0.0008,0.001,0.002};
    const double cvCuts[]={0.5,0.75,0.9,1.0,1.1,1.25,1.5,1.75,2.0};
    struct SceneBest { std::string d; int n,seed,bestAlgo; double density,cv,bestMs; };
    std::vector<SceneBest> bests;
    for(SceneType dist:dists) for(int n:SIZES) for(unsigned seed:SEEDS) {
        std::string dn=sceneName(dist);
        double best=1e100; int bestA=-1;
        for(const auto& r:records) if(r.dist==dn&&r.n==n&&r.seed==(int)seed&&r.threads==1) {
            if(r.avgMs<best) {best=r.avgMs;bestA=r.algo;}
        }
        // Recover feature values from the matching record.
        double den=0,cv=0;
        for(const auto& r:records) if(r.dist==dn&&r.n==n&&r.seed==(int)seed&&r.threads==1) {den=r.density;cv=r.cv;break;}
        if(bestA>=0) bests.push_back({dn,n,(int)seed,bestA,den,cv,best});
    }
    auto evalSweep=[&](const char* type,double threshold,double cvThreshold) {
        int exact=0,evaluated=0; std::vector<double> regrets;
        for(const auto& s:bests) {
            int smallCut=1500, largeCut=5000, sparseCut=10000;
            if(type=="SMALL_N") smallCut=(int)threshold;
            if(type=="LARGE_N") largeCut=(int)threshold;
            if(type=="SPARSE_N") sparseCut=(int)threshold;
            int chosen=selectRule(s.density,s.cv,s.n,
                type=="DENSITY"?threshold:0.0005,
                type=="CV"?threshold:1.1,
                smallCut,largeCut,sparseCut);
            double chosenMs=1e100;
            for(const auto& r:records) if(r.dist==s.d&&r.n==s.n&&r.seed==s.seed&&r.threads==1&&r.algo==chosen) {
                chosenMs=r.avgMs;break;
            }
            // Some algorithm/size combinations are deliberately not timed (e.g. BF > 2k).
            if(chosenMs>=1e99) continue;
            evaluated++;
            if(chosen==s.bestAlgo) exact++;
            regrets.push_back(chosenMs/s.bestMs);
        }
        std::sort(regrets.begin(),regrets.end());
        double med=regrets.empty()?0:regrets[regrets.size()/2];
        sweep<<type<<","<<threshold<<","<<cvThreshold<<","<<bests.size()<<","<<evaluated<<","
             <<(evaluated?100.0*exact/evaluated:0)<<","<<mean(regrets)<<","<<med<<"\n";
    };
    for(double x:densityCuts) evalSweep("DENSITY",x,1.1);
    for(double x:cvCuts) evalSweep("CV",x,x);
    const double smallCountCuts[]={1000,1250,1500,1750,2000};
    const double largeCountCuts[]={4000,4500,5000,5500,6000};
    const double sparseCountCuts[]={8000,9000,10000,11000,12000};
    for(double x:smallCountCuts) evalSweep("SMALL_N",x,1.1);
    for(double x:largeCountCuts) evalSweep("LARGE_N",x,1.1);
    for(double x:sparseCountCuts) evalSweep("SPARSE_N",x,1.1);

    // Sweep candidate CV cutoffs for the thread-reduction rule. For each scene,
    // compare the fastest available algorithm at the thread count requested by
    // the policy against the best measured thread tier.
    const double threadCvCuts[]={0.5,0.75,0.9,1.0,1.1,1.25,1.5,1.75,2.0};
    for(double cut:threadCvCuts) {
        std::vector<double> regrets; int exactBestTier=0, evaluated=0;
        for(SceneType dist:dists) for(int n:SIZES) for(unsigned seed:SEEDS) {
            std::string dn=sceneName(dist); double cv=0;
            for(const auto& r:records) if(r.dist==dn&&r.n==n&&r.seed==(int)seed&&r.threads==1) {cv=r.cv;break;}
            int requested=n>=10000?16:(n>=5000?8:(n>=2000?4:1));
            int selected=(cv>cut&&requested>2)?std::max(2,requested/2):requested;
            double best=1e100, selectedMs=1e100;
            int bestThread=1;
            for(int th:THREADS) {
                double fastest=1e100;
                for(const auto& r:records) if(r.dist==dn&&r.n==n&&r.seed==(int)seed&&r.threads==th&&r.algo!=0)
                    fastest=std::min(fastest,r.avgMs);
                if(fastest<best) {best=fastest;bestThread=th;}
                if(th==selected) selectedMs=fastest;
            }
            if(best<1e99&&selectedMs<1e99) {
                evaluated++;
                if(selected==bestThread) exactBestTier++;
                regrets.push_back(selectedMs/best);
            }
        }
        sweep<<"THREAD_CV,"<<cut<<","<<cut<<","<<bests.size()<<","<<evaluated<<","
             <<(evaluated?100.0*exactBestTier/evaluated:0)<<","<<mean(regrets)<<","
             <<(regrets.empty()?0:(std::sort(regrets.begin(),regrets.end()),regrets[regrets.size()/2]))<<"\n";
    }

    // CV threshold for thread reduction: report measured best thread by scene and
    // whether the current policy's halving would have selected a faster tier.
    // Raw data retains all per-thread measurements for transparent re-analysis.
    std::ofstream threadEval("thread_policy_analysis.csv");
    threadEval<<"distribution,object_count,seed,cv,requested_threads_before_cv,policy_threads_after_cv,best_measured_threads,before_ms,after_ms,best_ms\n";
    for(SceneType dist:dists) for(int n:SIZES) for(unsigned seed:SEEDS) {
        std::string dn=sceneName(dist); double cv=0;
        for(const auto& r:records) if(r.dist==dn&&r.n==n&&r.seed==(int)seed&&r.threads==1) {cv=r.cv;break;}
        int before=n>=10000?16:(n>=5000?8:(n>=2000?4:1));
        int after=(cv>1.5&&before>2)?std::max(2,before/2):before;
        double best=1e100,beforeMs=1e100,afterMs=1e100; int bestT=1;
        // Use SAP/grid/hash algorithms as current selector candidates and compare the fastest algorithm at each thread.
        for(int th:THREADS) {
            double fastest=1e100;
            for(const auto& r:records) if(r.dist==dn&&r.n==n&&r.seed==(int)seed&&r.threads==th&&r.algo!=0)
                fastest=std::min(fastest,r.avgMs);
            if(fastest<best) {best=fastest;bestT=th;}
            if(th==before) beforeMs=fastest;
            if(th==after) afterMs=fastest;
        }
        threadEval<<dn<<","<<n<<","<<seed<<","<<cv<<","<<before<<","<<after<<","<<bestT<<","
                  <<beforeMs<<","<<afterMs<<","<<best<<"\n";
    }

    std::ofstream info("threshold_calibration_README.txt");
    info<<"Threshold calibration benchmark completed.\n"
        <<"Scenes: 3 distributions x 13 object counts x 2 seeds = 78 scenes.\n"
        <<"Algorithms: Brute Force OpenMP for N<=2000; Uniform Grid, Spatial Hash, Sweep-and-Prune OpenMP for all sizes.\n"
        <<"Thread settings: 1,2,4,8,16; timed repetitions per setting: "<<repeats<<"; one warm-up.\n"
        <<"Cell size: "<<CELL_SIZE<<"; generator space size: "<<SPACE_SIZE<<".\n\n"
        <<"Files:\n threshold_scene_features.csv: measured features for each scene.\n"
        <<" threshold_raw_results.csv: every timed sample.\n"
        <<" threshold_summary.csv: mean and standard deviation by scene/algorithm/thread.\n"
        <<" threshold_sweep.csv: candidate density/CV cutoff performance against fastest measured algorithm at one thread.\n"
        <<" thread_policy_analysis.csv: measured thread-tier comparison for the count/CV policy.\n\n"
        <<"IMPORTANT LIMITATIONS:\n"
        <<"1) These are measurements on the machine where this program is run.\n"
        <<"2) Brute force is intentionally omitted above 2,000 objects to avoid excessive quadratic runtime; it is not a candidate in the current selector.\n"
        <<"3) Exact-match accuracy is sensitive to near-ties. Use runtime regret alongside it.\n"
        <<"4) Threshold sweeps use the same measured scenes for selecting and evaluating cutoffs; use a separate held-out seed set for a final generalization claim.\n"
        <<"5) Current feature density is N / bounding-box volume of sphere CENTRES, as implemented in SceneFeatures.cpp.\n"
        <<"6) The code uses the project's existing scene generator and collision implementations.\n";
    info.close();
    std::cout<<"\nDONE. CSV files and threshold_calibration_README.txt written to current working directory.\n";
    return 0;
}
