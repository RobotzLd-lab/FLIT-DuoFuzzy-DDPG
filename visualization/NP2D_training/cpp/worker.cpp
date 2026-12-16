#include <ompl/base/ScopedState.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/base/objectives/PathLengthOptimizationObjective.h>
#include <ompl/geometric/planners/informedtrees/FLITstar.h>
#include <nlohmann/json.hpp>
#include "../../ompl/pdt/src/factories/learned_flit/core_v1/policy.h"
namespace ddpg { using Policy=pdtlearned::Policy; }
#include "measure.h"
#include "pdt/factories/context_factory.h"
#include <chrono>
#include <iostream>
#include <random>
#include <array>
#include <set>
#include <stdexcept>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b-a).count();
}
struct Deadline : std::exception {};

int main(int argc, char **argv) {
    std::ostream protocol(std::cout.rdbuf());
    std::cout.rdbuf(std::cerr.rdbuf());
    ompl::msg::setLogLevel(ompl::msg::LOG_ERROR);
    try {
        if (argc==2 && std::string(argv[1])=="--clock-test") {
            const auto ns=std::chrono::nanoseconds(600000000);
            const auto mixed=std::chrono::duration<double>(.1)+std::chrono::nanoseconds(500000000);
            protocol<<json({{"nanoseconds_as_seconds",ddpg::seconds(ns)},
                {"mixed_duration_as_seconds",ddpg::seconds(mixed)}}).dump()<<std::endl;
            return 0;
        }
        if (argc == 3) {
            ddpg::Policy policy(argv[2]);
            if (std::string(argv[1]) == "--calibrate") {
                std::mt19937 rng(20261114); std::uniform_real_distribution<double> u(0, 1);
                std::vector<std::vector<double>> inputs(20000, std::vector<double>(3));
                for (auto &row : inputs) for (auto &x : row) x = u(rng);
                json result;
                volatile double sink = 0;
                for (const std::string kind : {"B", "K"}) {
                    std::vector<double> means;
                    for (int pass = 0; pass < 4; ++pass) {
                        const auto t = Clock::now();
                        for (const auto &row : inputs) sink += policy.action(kind, row);
                        if (pass) means.push_back(seconds(t, Clock::now())/inputs.size());
                    }
                    result[kind+"_passes"] = means;
                    std::sort(means.begin(), means.end()); result[kind+"_lookup_seconds"] = means[1];
                }
                result["inputs"] = 20000; result["warmup_passes"] = 1; result["timed_passes"] = 3;
                protocol << result.dump() << std::endl; return 0;
            }
            if (std::string(argv[1]) == "--lookup") {
                json inputs; std::cin >> inputs; json output = json::array();
                for (const auto &row : inputs) {
                    const auto obs = row.get<std::vector<double>>();
                    output.push_back({policy.continuous("B", obs), policy.continuous("K", obs)});
                }
                protocol << output.dump() << std::endl; return 0;
            }
            throw std::runtime_error("Unknown worker command");
        }
        std::string line;
        if (!std::getline(std::cin, line)) throw std::runtime_error("Missing episode request");
        const auto cfg = json::parse(line);
        const auto scene = cfg.at("scene"), settings = cfg.at("planner");
        const bool modeled = cfg.at("mode") == "train";
        const bool fixed = cfg.value("fixed", false);
        const bool record = cfg.value("trace", true);
        const double H = scene.at("maxTime");
        const double psiMinimum = cfg.contains("action_bounds") ? cfg.at("action_bounds").at("K").at(0).get<double>() : 3.0;
        if (psiMinimum != 1.0 && psiMinimum != 3.0) throw std::runtime_error("Unsupported action bounds");
        double cB = 0, cK = 0;
        if (modeled) {
            cB = cfg.at("calibration").at("B_lookup_seconds");
            cK = cfg.at("calibration").at("K_lookup_seconds");
            if (!(cB > 0 && cK > 0 && std::isfinite(cB) && std::isfinite(cK)))
                throw std::runtime_error("Missing native lookup calibration");
        }
        const bool np2 = scene.at("name") == "defaultNarrowPassage2D";
        const bool dw2 = scene.at("name") == "defaultDividingWalls2D";
        const bool ge2 = scene.at("name") == "defaultGoalEnclosure2D";
        const bool np4 = scene.at("name") == "defaultNarrowPassage4D";
        const bool np16 = scene.at("name") == "defaultNarrowPassage16D";
        const bool dw4 = scene.at("name") == "defaultDividingWalls4D";
        const bool dw8 = scene.at("name") == "defaultDividingWalls8D";
        const bool dw16 = scene.at("name") == "defaultDividingWalls16D";
        const bool ge4 = scene.at("name") == "defaultGoalEnclosure4D";
        const bool ge8 = scene.at("name") == "defaultGoalEnclosure8D";
        const bool ge16 = scene.at("name") == "defaultGoalEnclosure16D";
        const bool rr = scene.at("type") == "RandomRectangles";
        const unsigned dimension = (np2 || dw2 || ge2) ? 2 : rr ? scene.at("dimensions").get<unsigned>() : (np4 || dw4 || ge4 ? 4 : (np16 || dw16 || ge16 ? 16 : 8));
        const std::string expectedName = dw4 ? "defaultDividingWalls4D" : (dw8 ? "defaultDividingWalls8D" :
            (dw16 ? "defaultDividingWalls16D" : (np4 ? "defaultNarrowPassage4D" :
            (np16 ? "defaultNarrowPassage16D" : "defaultNarrowPassage8D"))));
        if (np2) {
            const double thickness = scene.at("wallThickness"), width = scene.at("passageWidth");
            const double expectedVolume = 1.0 - thickness * (1.0 - width);
            if (scene.at("type") != "NarrowPassage" || scene.at("dimensions") != 2 ||
                !std::isfinite(H) || H <= 0 || width <= 0 || thickness <= 0 ||
                std::abs(scene.at("free_volume").get<double>() - expectedVolume) > 1e-12 ||
                scene.at("boundarySideLengths") != json({1,1}) ||
                scene.at("collisionCheckResolution") != 5e-6)
                throw std::runtime_error("Invalid frozen NP2D scene");
        } else if (dw2 || ge2) {
            double volume;
            if (dw2) {
                const auto thickness = scene.at("wallThicknesses").get<std::vector<double>>();
                const auto gaps = scene.at("gapWidths").get<std::vector<double>>();
                if (scene.at("type") != "DividingWalls" || thickness.size() != scene.at("numWalls") ||
                    gaps.size() != scene.at("numGaps") || thickness.empty() || gaps.empty())
                    throw std::runtime_error("Invalid DW2D wall/gap contract");
                double wallSum=0, gapSum=0;
                for (double x:thickness) {
                    if (!(x>0 && x<1.0/(thickness.size()+1))) throw std::runtime_error("Overlapping DW walls");
                    wallSum+=x;
                }
                for (double x:gaps) {
                    if (!(x>0 && x<1.0/(gaps.size()+1))) throw std::runtime_error("Overlapping DW gaps");
                    gapSum+=x;
                }
                volume=1-wallSum*(1-gapSum);
            } else {
                const double outer=scene.at("goalOutsideWidth"), inner=scene.at("goalInsideWidth"), gap=scene.at("goalGapWidth");
                if (scene.at("type") != "GoalEnclosure" || !(outer>inner && inner>0 && gap>0 && gap<=inner) ||
                    scene.at("goal").at(1) != 0.)
                    throw std::runtime_error("Invalid GE2D enclosure contract");
                for (double x:scene.at("goal").get<std::vector<double>>())
                    if (std::abs(x)+outer/2>.5) throw std::runtime_error("GE enclosure outside boundary");
                volume=1-outer*outer+inner*inner+(outer-inner)/2*gap;
            }
            if (scene.at("dimensions") != 2 || !std::isfinite(H) || H<=0 ||
                scene.at("boundarySideLengths") != json({1,1}) || scene.at("collisionCheckResolution") != 5e-6 ||
                std::abs(scene.at("free_volume").get<double>()-volume)>1e-12 ||
                scene.at("freeSpaceVolume") != scene.at("free_volume"))
                throw std::runtime_error("Invalid frozen 2D geometry/measure");
        } else if (rr) {
            const double volume = scene.at("free_volume");
            if ((dimension != 2 && dimension != 4 && dimension != 8 && dimension != 16) || !std::isfinite(H) || H <= 0 ||
                !std::isfinite(volume) || volume <= 0 || volume > 1 ||
                scene.at("freeSpaceVolume") != scene.at("free_volume") ||
                scene.at("fixedObstacles").size() != scene.at("numObstacles").get<std::size_t>())
                throw std::runtime_error("Worker invalid fixed RR scene");
            if (dimension==2) {
                std::vector<std::array<double,4>> boxes;
                std::set<double> xs;
                for (const auto& row:scene.at("fixedObstacles")) {
                    const auto c=row.at("center").get<std::vector<double>>();
                    const auto w=row.at("widths").get<std::vector<double>>();
                    if (c.size()!=2 || w.size()!=2) throw std::runtime_error("RR2D rectangle dimension mismatch");
                    const std::array<double,4> box{std::max(-.5,c[0]-w[0]/2),std::min(.5,c[0]+w[0]/2),
                        std::max(-.5,c[1]-w[1]/2),std::min(.5,c[1]+w[1]/2)};
                    boxes.push_back(box);xs.insert(box[0]);xs.insert(box[1]);
                }
                double area=0.;
                for (auto it=xs.begin();it!=xs.end();) {
                    const double left=*it++;
                    if(it==xs.end())break;
                    const double right=*it;
                    std::vector<std::pair<double,double>> ys;
                    for(const auto& b:boxes)if(b[0]<right && b[1]>left)ys.emplace_back(b[2],b[3]);
                    std::sort(ys.begin(),ys.end());double end=-.5,length=0.;
                    for(const auto& y:ys){length+=std::max(0.,y.second-std::max(y.first,end));end=std::max(end,y.second);}
                    area+=(right-left)*length;
                }
                if(scene.at("boundarySideLengths")!=json({1,1}) || scene.at("collisionCheckResolution")!=5e-6 ||
                    std::abs(volume-(1-area))>1e-12)
                    throw std::runtime_error("RR2D exact union free-area mismatch");
            }
        } else if (ge4) {
            const double outer = scene.at("goalOutsideWidth"), inner = scene.at("goalInsideWidth"), gap = scene.at("goalGapWidth");
            const bool original = outer == .25 && inner == .2 && gap == .2;
            const bool revised = outer == .275 && inner == .2 && gap == .16;
            const bool thinner = (outer == .25 && inner == .225 && gap == .2) ||
                (outer == .25 && inner == .22 && gap == .22) ||
                (outer == .225 && inner == .2 && gap == .2);
            const double volume = 1-std::pow(outer,4)+std::pow(inner,4)+(outer-inner)/2*std::pow(gap,3);
            if (scene.at("type") != "GoalEnclosure" || scene.at("dimensions") != 4 ||
                !((H == .1 && original) || (H == .2 && (original || revised || thinner))) ||
                std::abs(scene.at("free_volume").get<double>()-volume) > 1e-12 ||
                scene.at("boundarySideLengths") != json({1,1,1,1}) ||
                scene.at("start") != json({-.2,0,0,0}) || scene.at("goal") != json({.2,0,0,0}) ||
                scene.at("collisionCheckResolution") != 5e-6)
                throw std::runtime_error("Worker goal-enclosure geometry differs from registered scene");
        } else if (ge8) {
            const double outer = scene.at("goalOutsideWidth"), inner = scene.at("goalInsideWidth"), gap = scene.at("goalGapWidth");
            const double volume = 1-std::pow(outer,8)+std::pow(inner,8)+(outer-inner)/2*std::pow(gap,7);
            const bool stage1 = (outer == .25 || outer == .225) && inner == .2 && gap == .2;
            const bool stage2 = outer == .225 && (inner == .2 || inner == .21) && gap == .22;
            if (scene.at("type") != "GoalEnclosure" || scene.at("dimensions") != 8 || H != .5 ||
                !(stage1 || stage2) ||
                std::abs(scene.at("free_volume").get<double>()-volume) > 1e-12 ||
                scene.at("boundarySideLengths") != json({1,1,1,1,1,1,1,1}) ||
                scene.at("start") != json({-.2,0,0,0,0,0,0,0}) ||
                scene.at("goal") != json({.2,0,0,0,0,0,0,0}) ||
                scene.at("collisionCheckResolution") != 5e-6)
                throw std::runtime_error("Worker GE8 geometry differs from registered scene");
        } else if (ge16) {
            const double outer = scene.at("goalOutsideWidth"), inner = scene.at("goalInsideWidth"), gap = scene.at("goalGapWidth");
            const double volume = 1-std::pow(outer,16)+std::pow(inner,16)+(outer-inner)/2*std::pow(gap,15);
            const bool registeredWidth = outer == .2 && gap == .2 &&
                (inner == .05 || inner == .06 || inner == .075 || inner == .1 || inner == .15 || inner == .18 || inner == .19);
            std::vector<double> boundary(16,1.), start(16,0.), goal(16,0.);
            start[0] = -.2; goal[0] = scene.at("goal").at(0).get<double>();
            const bool registeredGoal = goal[0] == .2 || goal[0] == 0. || goal[0] == .05;
            if (scene.at("type") != "GoalEnclosure" || scene.at("dimensions") != 16 ||
                !(H == .5 || H == 1. || H == 3. || H == 6.) || !registeredWidth || !registeredGoal ||
                std::abs(scene.at("free_volume").get<double>()-volume) > 1e-12 ||
                scene.at("boundarySideLengths") != json(boundary) ||
                scene.at("start") != json(start) || scene.at("goal") != json(goal) ||
                scene.at("collisionCheckResolution") != 5e-6)
                throw std::runtime_error("Worker GE16 geometry differs from registered scene");
        } else if (dw4 || dw8 || dw16) {
            if (scene.at("type") != "DividingWalls" || scene.at("dimensions") != dimension || H != (dw4 ? .3 : (dw8 ? .6 : 1.)) ||
                scene.at("free_volume") != .836 || scene.at("collisionCheckResolution") != 5e-6 ||
                scene.at("numWalls") != 3 || scene.at("wallThicknesses") != json({.05,.1,.05}) ||
                scene.at("numGaps") != 6 || scene.at("gapWidths") != json({.05,.03,.01,.01,.03,.05}))
                throw std::runtime_error("Worker dividing-walls geometry differs from registered scene");
        } else if (scene.at("name") != expectedName || scene.at("dimensions") != dimension ||
            H != (np4 ? .35 : (np16 ? 1. : .6)) || scene.at("collisionCheckResolution") != 5e-6 ||
            scene.at("free_volume") != (np4 ? .804 : .807) ||
            scene.at("wallThickness") != .2 || scene.at("passageWidth") != (np4 ? .02 : .035) ||
            scene.at("wallOffset") != 0 || scene.at("passageOffset") != .1)
            throw std::runtime_error("Worker scene differs from supported frozen scene");
        std::shared_ptr<ddpg::Policy> table;
        if (!modeled && !fixed && cfg.at("mode") != "geometry") table = std::make_shared<ddpg::Policy>(cfg.at("table").get<std::string>());
        const auto seed = cfg.at("seed").get<unsigned int>();
        const std::string nativeConfig=cfg.at("native_context_config");
        const char *args[]={"ddpg_worker","-c",nativeConfig.c_str()};
        auto contextConfig=std::make_shared<pdt::config::Configuration>(3,args);
        ompl::RNG::setSeed(seed);
        pdt::factories::ContextFactory contextFactory(contextConfig);
        auto context=contextFactory.create(scene.at("name").get<std::string>());
        std::vector<std::string> contextKeys{"type", "dimensions", "goalType", "start", "goal", "boundarySideLengths",
             "maxTime", "collisionCheckResolution"};
        if (rr) {
            for (const auto key : {"numObstacles", "minSideLength", "maxSideLength", "fixedObstacles", "freeSpaceVolume"})
                contextKeys.push_back(key);
        } else if (ge2 || ge4 || ge8 || ge16) {
            for (const auto key : {"goalOutsideWidth", "goalInsideWidth", "goalGapWidth"})
                contextKeys.push_back(key);
        } else if (dw2 || dw4 || dw8 || dw16) {
            for (const auto key : {"numWalls", "wallThicknesses", "numGaps", "gapWidths"})
                contextKeys.push_back(key);
        } else {
            for (const auto key : {"wallThickness", "wallOffset", "passageWidth", "passageOffset"})
                contextKeys.push_back(key);
        }
        for (const auto& key : contextKeys)
            if (contextConfig->get<json>("context/"+scene.at("name").get<std::string>()+"/"+key) != scene.at(key))
                throw std::runtime_error("Worker native context mismatch: "+key);
        if ((dw2 || ge2) && contextConfig->get<json>("context/"+scene.at("name").get<std::string>()+"/freeSpaceVolume") != scene.at("free_volume"))
            throw std::runtime_error("Worker native free-area mismatch");
        const auto objectiveName=contextConfig->get<std::string>("context/"+scene.at("name").get<std::string>()+"/objective");
        if (contextConfig->get<json>("objective/"+objectiveName+"/type") != scene.at("objective"))
            throw std::runtime_error("Worker objective mismatch");
        auto si=context->getSpaceInformation();
        auto space=context->getStateSpace();
        if (space->getDimension()!=dimension) throw std::runtime_error("Native dimension mismatch");
        if (cfg.at("mode") == "geometry") {
            json states = json::array(), motions = json::array();
            for (const auto &row : cfg.at("probe_states")) {
                ompl::base::ScopedState<> state(space);
                for (unsigned j=0; j<dimension; ++j) state[j]=row.at(j).get<double>();
                states.push_back(si->isValid(state.get()));
            }
            for (const auto &pair : cfg.at("probe_motions")) {
                ompl::base::ScopedState<> from(space), to(space);
                for (unsigned j=0; j<dimension; ++j) {
                    from[j]=pair.at(0).at(j).get<double>(); to[j]=pair.at(1).at(j).get<double>();
                }
                motions.push_back(si->checkMotion(from.get(),to.get()));
            }
            protocol << json({{"dimension",space->getDimension()},{"states",states},{"motions",motions}}).dump() << std::endl;
            return 0;
        }
        // Same timed factory boundary as PDT: planner + new problem + binding.
        const auto factoryStart = Clock::now();
        auto planner = std::make_shared<ompl::geometric::FLITstar>(si);
        auto problem=context->instantiateNewProblemDefinition();
        planner->setProblemDefinition(problem);
        double setupSeconds = seconds(factoryStart, Clock::now());
        planner->setTrainningMode(false); planner->setUseOptimizedDeployment(false);
        planner->setUseKNearest(true); planner->setUseAdaptiveBatchSize(true);
        planner->setEnablePathShortcuts(false); planner->setSamplingBias(0);
        planner->setRadiusFactor(settings.at("radiusFactor"));
        planner->setLearnedEnvironment(scene.at("free_volume"), settings.at("rgg_eta"));
        planner->enablePruning(settings.at("enablePruning"));
        planner->setInitialBatchSize(settings.at("initialBatchSize"));
        planner->setInitialNumberOfSparseCollisionChecks(settings.at("numInitialCollisionChecks"));
        if(settings.contains("initialSuboptimalityFactor"))
            planner->setSuboptimalityFactor(settings.at("initialSuboptimalityFactor").get<double>());
        planner->trackApproximateSolutions(false);
        // B/K handlers are installed before setup (setup currently makes no NN queries).
        Clock::time_point begun;
        double excluded=0, modeledLookup=0, observationSeconds=0, policySeconds=0;
        unsigned long seq=0, Bcalls=0, Kcalls=0, batchStartAttempts=0;
        double decisionTime=0, observationStart=0; unsigned long decisionSeq=0;
        Clock::time_point observationWall;
        json trace=json::array(), solutions=json::array(), batches=json::array();
        std::vector<std::shared_ptr<ompl::geometric::PathGeometric>> paths;
        bool solving=false;
        const auto active = [&]() { return setupSeconds + (solving ? seconds(begun, Clock::now()) : 0) - excluded + modeledLookup; };
        planner->setDDPGBefore([&](const std::string &kind) {
            if (!solving) throw std::runtime_error("Unexpected learned query during setup");
            if (active() >= H) throw Deadline();
            if (kind=="B") batchStartAttempts=planner->ddpgSamplingAttempts();
            decisionTime = active(); decisionSeq = ++seq;
            observationStart = decisionTime; observationWall = Clock::now();
        });
        planner->setPaperAction([&](const std::string &kind, const std::vector<double> &obs) {
            observationSeconds += seconds(observationWall, Clock::now());
            const auto processing = Clock::now();
            const bool deadlineBeforeAction = active() >= H;
            if (deadlineBeforeAction) throw Deadline();
            const auto stats = planner->ddpgStatistics();
            double value;
            if (modeled) {
                protocol << json({{"event","decision"},{"kind",kind},{"seq",decisionSeq},
                    {"time",decisionTime},{"observation",obs},{"statistics",stats}}).dump() << std::endl;
                if (!std::getline(std::cin, line)) throw std::runtime_error("Controller disconnected");
                const auto reply = json::parse(line);
                if (reply.at("seq").get<unsigned long>() != decisionSeq) throw std::runtime_error("Decision ID mismatch");
                value = reply.at("action").get<double>();
                const double blocked = seconds(processing, Clock::now());
                excluded += blocked; policySeconds += blocked;
                modeledLookup += kind == "B" ? cB : cK;
            } else {
                value = fixed ? (kind == "B" ? 110.0 : 9.0) : table->action(kind, obs);
                policySeconds += seconds(processing, Clock::now());
            }
            if (!std::isfinite(value) || value < (kind=="B" ? 20 : psiMinimum) || value > (kind=="B" ? 200 : 15))
                throw std::runtime_error("Invalid DDPG action");
            if (kind == "B") value = std::floor(value+.5);
            // A finished observation/policy may exhaust H: no fake action is logged.
            if (active() >= H) throw Deadline();
            const auto logStart = Clock::now();
            if (record) trace.push_back({{"event","decision"},{"kind",kind},{"seq",decisionSeq},
                {"time",decisionTime},{"observation",obs},{"statistics",stats},{"action",value}});
            if (modeled) excluded += seconds(logStart, Clock::now());
            (kind=="B" ? Bcalls : Kcalls)++;
            return value;
        });
        planner->paperSolutionCallback_ = [&]() {
            const double t=active(); const auto id=++seq;
            const auto logStart=Clock::now();
            const auto path=std::dynamic_pointer_cast<ompl::geometric::PathGeometric>(problem->getSolutionPath());
            solutions.push_back({{"event","solution"},{"seq",id},{"time",t},{"cost",path->length()}});
            paths.push_back(path);
            if (modeled) excluded += seconds(logStart,Clock::now());
        };
        planner->ddpgBatchCallback_ = [&](bool committed, unsigned int requested) {
            const auto logStart=Clock::now();
            batches.push_back({{"seq",++seq},{"committed",committed},{"requested",requested},
                {"time",active()},{"sampling_attempts",planner->ddpgSamplingAttempts()},
                {"batch_id",batches.size()+1},{"accepted",committed ? requested : planner->ddpgPending()},
                {"attempts",planner->ddpgSamplingAttempts()-batchStartAttempts}});
            if (modeled) excluded += seconds(logStart,Clock::now());
        };
        const auto setupStart=Clock::now(); planner->setup();
        setupSeconds += seconds(setupStart,Clock::now()); planner->setLocalSeed(seed);
        begun=Clock::now(); solving=true;
        try {
            if (setupSeconds < H) planner->solve(ompl::base::PlannerTerminationCondition([&]() { return active() >= H; }));
        } catch (const Deadline &) {}
        const double end=active(), wall=setupSeconds+seconds(begun,Clock::now());
        bool valid=true; for (const auto &path : paths) valid &= path->check();
        if (!valid) throw std::runtime_error("A recorded exact path failed full collision validation");
        protocol << json({{"event","done"},{"seq",++seq},{"time",end},{"wall_seconds",wall},
            {"setup_seconds",setupSeconds},{"excluded_seconds",excluded},{"modeled_lookup_seconds",modeledLookup},
            {"policy_seconds",policySeconds},{"observation_seconds",observationSeconds},
            {"B_calls",Bcalls},{"K_calls",Kcalls},{"NN_calls",planner->ddpgNNCalls()},
            {"neighbor_cache_hits",planner->ddpgCacheHits()},{"trace",trace},{"solutions",solutions},{"batches",batches},
            {"valid",valid},{"mode",cfg.at("mode")},{"seed",seed}}).dump() << std::endl;
        return 0;
    } catch (const std::exception &e) {
        protocol << json({{"event","error"},{"message",e.what()}}).dump() << std::endl; return 1;
    }
}
