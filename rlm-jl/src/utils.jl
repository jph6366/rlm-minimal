const MessageDict = Dict{String, String}

function findcodeblocks(text::AbstractString)::Vector{String}
    pattern = r"```repl\s*\n(.*?)\n```"s
    results = String[]
    for m in eachmatch(pattern, String(text))
        push!(results, strip(String(m.captures[1])))
    end
    return results
end

function findfinalanswer(text::AbstractString)::Union{Nothing, Tuple{String, String}}
    s = String(text)
    finalvarmatch = match(r"^\s*FINAL_VAR\((.*?)\)"ms, s)
    if !isnothing(finalvarmatch)
        return ("FINAL_VAR", strip(String(finalvarmatch.captures[1])))
    end

    finalmatch = match(r"^\s*FINAL\((.*?)\)"ms, s)
    if !isnothing(finalmatch)
        return ("FINAL", strip(String(finalmatch.captures[1])))
    end

    return nothing
end

function addexecutionresulttomessages!(
    messages::Vector{MessageDict},
    code::AbstractString,
    result::AbstractString;
    maxcharacterlength::Int = 100_000,
)::Vector{MessageDict}
    resstr = String(result)
    if length(resstr) > maxcharacterlength
        idx = nextind(resstr, 0, maxcharacterlength)
        resstr = first(resstr, idx) * "..."
    end

    push!(
        messages,
        Dict(
            "role" => "user",
            "content" => "Code executed:\n```julia\n$(code)\n```\n\nREPL output:\n$(resstr)",
        ),
    )
    return messages
end

function formatexecutionresult(
    stdout::AbstractString,
    stderr::AbstractString,
    localsdict::AbstractDict;
    truncatelength::Int = 100,
)::String
    resultparts = String[]
    reservedkeys = Set(["__builtins__", "__name__", "__doc__"])

    if !isempty(stdout)
        push!(resultparts, "\n$(stdout)")
    end

    if !isempty(stderr)
        push!(resultparts, "\n$(stderr)")
    end

    importantvars = Dict{String, String}()
    for (k, v) in localsdict
        key = string(k)
        (startswith(key, "_") || key in reservedkeys) && continue
        try
            if v isa Union{AbstractString, Number, Bool, AbstractVector, AbstractDict, Tuple}
                if v isa AbstractString && length(v) > truncatelength
                    idx = nextind(v, 0, truncatelength)
                    importantvars[key] = "'$(first(v, idx))...'"
                else
                    importantvars[key] = repr(v)
                end
            else
                importantvars[key] = "<$(typeof(v))>"
            end
        catch
            importantvars[key] = "<$(typeof(v))>"
        end
    end

    if !isempty(importantvars)
        push!(resultparts, "REPL variables: $(collect(keys(importantvars)))\n")
    end

    return isempty(resultparts) ? "No output" : join(resultparts, "\n\n")
end

logexecution!(::Nothing, args...) = nothing
logexecution!(logger, code, stdout, stderr, exectime) =
    logexecution(logger, code, stdout, stderr, exectime)

displaylast!(::Nothing) = nothing
displaylast!(logger) = displaylast(logger)

logtoolexecution!(::Nothing, args...) = nothing
logtoolexecution!(logger, toolname, payload) =
    logtoolexecution(logger, toolname, payload)

function executecode(
    replenv::REPLEnv,
    code::AbstractString,
    replenvlogger = nothing,
    logger = nothing,
)::String
    try
        result = codeexecution(replenv, code)
        formatted = formatexecutionresult(result.stdout, result.stderr, result.locals)
        logexecution!(replenvlogger, code, result.stdout, result.stderr, result.executiontime)
        displaylast!(replenvlogger)
        logtoolexecution!(logger, "CODE_EXECUTION", formatted)
        return formatted
    catch err
        return "Error executing code: $(sprint(showerror, err))"
    end
end

function processcodeexecution!(
    response::AbstractString,
    messages::Vector{MessageDict},
    replenv::REPLEnv,
    replenvlogger = nothing,
    logger = nothing,
)::Vector{MessageDict}
    for code in findcodeblocks(response)
        executionresult = executecode(replenv, code, replenvlogger, logger)
        addexecutionresulttomessages!(messages, code, executionresult)
    end
    return messages
end

function checkforfinalanswer(
    response::AbstractString,
    replenv::REPLEnv,
    logger = nothing,
)::Union{Nothing, String}
    found = findfinalanswer(response)
    isnothing(found) && return nothing

    answertype, content = found
    if answertype == "FINAL"
        return content
    elseif answertype == "FINAL_VAR"
        varname = strip(content, [' ', '\t', '"', '\'', '\n', '\r'])
        try
            if haskey(replenv.locals, varname)
                return string(replenv.locals[varname])
            else
                errmsg = "Variable '$(varname)' not found in REPL environment"
                logtoolexecution!(logger, "FINAL_VAR", errmsg)
                return nothing
            end
        catch err
            errmsg = "Error retrieving variable '$(varname)': $(sprint(showerror, err))"
            println("ERROR MESSAGE ", errmsg)
            logtoolexecution!(logger, "FINAL_VAR", errmsg)
            return nothing
        end
    end

    return nothing
end

function convertcontextforrepl(context)
    if context isa AbstractDict
        return Dict{String, Any}(string(k) => v for (k, v) in context), nothing
    elseif context isa AbstractString
        return nothing, String(context)
    elseif context isa AbstractVector
        if !isempty(context) && first(context) isa AbstractDict
            firstelem = first(context)
            if haskey(firstelem, "content") || haskey(firstelem, :content)
                extracted = Any[
                    haskey(msg, "content") ? msg["content"] : get(msg, :content, "")
                    for msg in context
                ]
                return extracted, nothing
            end
        end
        return Vector{Any}(collect(context)), nothing
    else
        return context, nothing
    end
end
