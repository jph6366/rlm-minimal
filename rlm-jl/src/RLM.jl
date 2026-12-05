module RLM

using JSON
using LlamaCpp

export RLM, ContextJSONType, ContextVarType, RLMContextInput
export completion, costsummary, reset!
export SubRLM, RLMRepl, setupcontext!
export REPLResult, REPLEnv, loadcontext, codeexecution, getcostsummary
export findcodeblocks, findfinalanswer, addexecutionresulttomessages!,
       formatexecutionresult, executecode, processcodeexecution!,
       checkforfinalanswer, convertcontextforrepl
export DEFAULTQUERY, REPLSYSTEMPROMPT, buildsystemprompt, userprompt, nextactionprompt

include("rlm.jl")
include("repl.jl")
include("utils.jl")
include("prompts.jl")
include("rlmrepl.jl")

end
