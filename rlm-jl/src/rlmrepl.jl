const RLMContextInput = Union{Vector{String}, String, Vector{Dict{String, String}}}

logquerystart!(::Nothing, query) = nothing
logquerystart!(logger, query) = logquerystart(logger, query)

loginitialmessages!(::Nothing, messages) = nothing
loginitialmessages!(logger, messages) = loginitialmessages(logger, messages)

logmodelresponse!(::Nothing, response; hastoolcalls::Bool = false) = nothing
logmodelresponse!(logger, response; hastoolcalls::Bool = false) =
    logmodelresponse(logger, response; hastoolcalls = hastoolcalls)

logfinalresponse!(::Nothing, finalanswer) = nothing
logfinalresponse!(logger, finalanswer) = logfinalresponse(logger, finalanswer)

mutable struct RLMRepl <: RLM
    modelpath::String
    recursivemodelpath::String
    ngpulayers::Int
    extraargs::Cmd
    llm::RLM
    replenv::Union{REPLEnv, Nothing}
    depth::Int
    maxiterations::Int
    logger::Any
    replenvlogger::Any
    messages::Vector{MessageDict}
    query::Union{String, Nothing}

    function RLMRepl(;
        modelpath::AbstractString,
        recursivemodelpath::Union{AbstractString, Nothing} = nothing,
        ngpulayers::Int = -1,
        extraargs::Cmd = ``,
        llm::Union{RLM, Nothing} = nothing,
        maxiterations::Int = 20,
        depth::Int = 0,
        logger = nothing,
        replenvlogger = nothing,
    )
        rootpath = String(modelpath)
        subpath = isnothing(recursivemodelpath) ? rootpath : String(recursivemodelpath)
        client = isnothing(llm) ? SubRLM(rootpath; ngpulayers = ngpulayers, extraargs = extraargs) : llm

        return new(
            rootpath,
            subpath,
            ngpulayers,
            extraargs,
            client,
            nothing,
            depth,
            maxiterations,
            logger,
            replenvlogger,
            MessageDict[],
            nothing,
        )
    end
end

function setupcontext!(
    rlm::RLMRepl,
    context::RLMContextInput,
    query::Union{AbstractString, Nothing} = nothing,
)::Vector{MessageDict}
    resolvedquery = isnothing(query) ? DEFAULTQUERY : String(query)
    rlm.query = resolvedquery
    logquerystart!(rlm.logger, resolvedquery)

    rlm.messages = buildsystemprompt()
    loginitialmessages!(rlm.logger, rlm.messages)

    contextdata, contextstr = convertcontextforrepl(context)

    rlm.replenv = REPLEnv(
        recursivemodelpath = rlm.recursivemodelpath,
        ngpulayers = rlm.ngpulayers,
        extraargs = rlm.extraargs,
        contextjson = contextdata,
        contextstr = contextstr,
    )

    return rlm.messages
end

function completion(
    rlm::RLMRepl,
    context::RLMContextInput,
    query::Union{AbstractString, Nothing} = nothing,
)::String
    resolvedquery = isnothing(query) ? DEFAULTQUERY : String(query)
    rlm.messages = setupcontext!(rlm, context, resolvedquery)

    lastiteration = 0
    for iteration in 0:(rlm.maxiterations - 1)
        lastiteration = iteration

        promptmessages = vcat(rlm.messages, [nextactionprompt(resolvedquery; iteration = iteration)])
        response = completion(rlm.llm, promptmessages)

        codeblocks = findcodeblocks(response)
        hastoolcalls = !isempty(codeblocks)
        logmodelresponse!(rlm.logger, response; hastoolcalls = hastoolcalls)

        if hastoolcalls
            processcodeexecution!(
                response,
                rlm.messages,
                rlm.replenv,
                rlm.replenvlogger,
                rlm.logger,
            )
        else
            push!(
                rlm.messages,
                Dict("role" => "assistant", "content" => "You responded with:\n" * response),
            )
        end

        finalanswer = checkforfinalanswer(response, rlm.replenv, rlm.logger)
        if !isnothing(finalanswer)
            logfinalresponse!(rlm.logger, finalanswer)
            return finalanswer
        end
    end

    println("No final answer found in any iteration")
    push!(rlm.messages, nextactionprompt(resolvedquery; iteration = lastiteration, finalanswer = true))
    finalanswer = completion(rlm.llm, rlm.messages)
    logfinalresponse!(rlm.logger, finalanswer)

    return finalanswer
end

function costsummary(::RLMRepl)::Dict{String, Float64}
    throw(ErrorException("Cost tracking not implemented for RLM REPL."))
end

function reset!(rlm::RLMRepl)
    rlm.replenv = REPLEnv(
        recursivemodelpath = rlm.recursivemodelpath,
        ngpulayers = rlm.ngpulayers,
        extraargs = rlm.extraargs,
    )
    empty!(rlm.messages)
    rlm.query = nothing
    return nothing
end
