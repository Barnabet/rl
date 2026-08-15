cmake_minimum_required(VERSION 3.8)

project("BotMain")

# Env library (V2Obs, rewards, replay state setter, env factory)
file(GLOB_RECURSE BOT_ENV_SRC "src/*.cpp" "src/*.h")
add_library(BotEnv STATIC ${BOT_ENV_SRC})
target_include_directories(BotEnv PUBLIC "src")
# RocketSim internals (BallPredTracker, RLConst) aren't exported by the RocketSim target
target_include_directories(BotEnv PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../GigaLearnCPP/RLGymCPP/RocketSim/src")
target_link_libraries(BotEnv PUBLIC GigaLearnCPP)
set_target_properties(BotEnv PROPERTIES CXX_STANDARD 20)

# Training entry point (named BotTrain: the binary can't be called BotMain because
# the build dir already contains a BotMain/ subdirectory)
# EvalMatch.cpp (--eval-match mode) needs libtorch directly plus GigaLearn's
# private headers (ModelSet / PPOLearner::InferActionsFromModels), like ParityTest
find_package(Torch REQUIRED)
add_executable(BotTrain "main/BotMain.cpp" "main/EvalMatch.cpp")
target_link_libraries(BotTrain PRIVATE BotEnv "${TORCH_LIBRARIES}")
target_compile_options(BotTrain PRIVATE ${TORCH_CXX_FLAGS})
target_include_directories(BotTrain PRIVATE
	"${CMAKE_CURRENT_SOURCE_DIR}/../GigaLearnCPP/src"
	"${CMAKE_CURRENT_SOURCE_DIR}/../GigaLearnCPP/src/private")
set_target_properties(BotTrain PROPERTIES CXX_STANDARD 20)

# Parity test (needs libtorch directly for torch::jit::load, plus GigaLearn's
# private headers for the attention-mode ModelSet/PPOLearner forward)
find_package(Torch REQUIRED)
add_executable(ParityTest "main/ParityTest.cpp")
target_link_libraries(ParityTest PRIVATE BotEnv "${TORCH_LIBRARIES}")
target_compile_options(ParityTest PRIVATE ${TORCH_CXX_FLAGS})
target_include_directories(ParityTest PRIVATE
	"${CMAKE_CURRENT_SOURCE_DIR}/../GigaLearnCPP/src"
	"${CMAKE_CURRENT_SOURCE_DIR}/../GigaLearnCPP/src/private")
set_target_properties(ParityTest PROPERTIES CXX_STANDARD 20)
