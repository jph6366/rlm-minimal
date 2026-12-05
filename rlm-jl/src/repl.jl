struct REPLResult
    stdout::String
    stderr::String
    locals::Dict{String, Any}
    executiontime::Union{Float64, Nothing}
end

REPLResult(stdout::String, stderr::String, locals::Dict{String, Any}) =
    REPLResult(stdout, stderr, locals, nothing)

function Base.show(io::IO, r::REPLResult)
    print(
        io,
        "REPLResult(stdout=", repr(r.stdout),
        ", stderr=", repr(r.stderr),
        ", locals=", r.locals,
        ", executiontime=", r.executiontime, ")",
    )
end

mutable struct REPLEnv
    originalcwd::String
    tempdir::String
    subrlm::RLM
    mod::Module
    locals::Dict{String, Any}
    rlock::ReentrantLock

    function REPLEnv(;
        recursivemodelpath::AbstractString,
        ngpulayers::Int = -1,
        extraargs::Cmd = ``,
        contextjson::Union{Nothing, ContextJSONType} = nothing,
        contextstr::Union{Nothing, String} = nothing,
        setupcode::Union{Nothing, String} = nothing,
    )
        originalcwd = pwd()
        tempdir = mktempdir(prefix = "repl_env_")
        subrlm = SubRLM(recursivemodelpath; ngpulayers = ngpulayers, extraargs = extraargs)

        mod = Module(gensym(:REPLSandbox))

        env = new(
            originalcwd,
            tempdir,
            subrlm,
            mod,
            Dict{String, Any}(),
            ReentrantLock(),
        )

        finalizer(env) do e
            try
                rm(e.tempdir; recursive = true, force = true)
            catch
            end
        end

        llmqueryfn = (prompt::AbstractString) -> completion(env.subrlm, String(prompt))
        parsejsonfn = (s::AbstractString) -> JSON3.read(String(s))
        function finalvarfn(variablename::AbstractString)::String
            cleanname = strip(String(variablename), [' ', '\t', '"', '\'', '\n', '\r'])
            try
                if haskey(env.locals, cleanname)
                    return string(env.locals[cleanname])
                elseif isdefined(env.mod, Symbol(cleanname))
                    return string(getfield(env.mod, Symbol(cleanname)))
                else
                    return "Error: Variable '$(cleanname)' not found in REPL environment"
                end
            catch err
                return "Error retrieving variable '$(cleanname)': $(sprint(showerror, err))"
            end
        end

        Core.eval(mod, :(llm_query = $llmqueryfn))
        Core.eval(mod, :(parse_json = $parsejsonfn))
        Core.eval(mod, :(FINAL_VAR = $finalvarfn))

        loadcontext(env; contextjson = contextjson, contextstr = contextstr)

        if !isnothing(setupcode)
            codeexecution(env, setupcode)
        end

        return env
    end
end

function loadcontext(
    env::REPLEnv;
    contextjson::Union{Nothing, ContextJSONType} = nothing,
    contextstr::Union{Nothing, String} = nothing,
)
    if !isnothing(contextjson)
        contextpath = joinpath(env.tempdir, "context.json")
        open(contextpath, "w") do io
            write(io, JSON3.write(contextjson))
        end
        contextcode = """
        open($(repr(contextpath)), "r") do f
            global context = parse_json(read(f, String))
        end
        """
        codeexecution(env, contextcode)
    end

    if !isnothing(contextstr)
        contextpath = joinpath(env.tempdir, "context.txt")
        open(contextpath, "w") do io
            write(io, contextstr)
        end
        contextcode = """
        open($(repr(contextpath)), "r") do f
            global context = read(f, String)
        end
        """
        codeexecution(env, contextcode)
    end
end

function captureoutput(f::Function, rlock::ReentrantLock)
    Base.lock(rlock) do
        outpipe = Pipe()
        errpipe = Pipe()
        Base.link_pipe!(outpipe; reader_supports_async = true, writer_supports_async = true)
        Base.link_pipe!(errpipe; reader_supports_async = true, writer_supports_async = true)

        outtask = @async String(read(outpipe))
        errtask = @async String(read(errpipe))

        result = nothing
        try
            redirect_stdout(outpipe.in) do
                redirect_stderr(errpipe.in) do
                    result = f()
                end
            end
        finally
            close(outpipe.in)
            close(errpipe.in)
        end

        outstr = fetch(outtask)
        errstr = fetch(errtask)
        close(outpipe.out)
        close(errpipe.out)

        return result, outstr, errstr
    end
end

function synclocals!(env::REPLEnv)
    reserved = Set([:eval, :include, :llm_query, :parse_json, :FINAL_VAR, Symbol(nameof(env.mod))])
    for sym in names(env.mod; all = true, imported = true)
        sym in reserved && continue
        startswith(string(sym), '#') && continue
        isdefined(env.mod, sym) || continue
        env.locals[string(sym)] = getfield(env.mod, sym)
    end
end

function codeexecution(env::REPLEnv, code::AbstractString)::REPLResult
    starttime = time()
    stdoutcontent = ""
    stderrcontent = ""

    (_, stdoutcontent, stderrcontent) = captureoutput(env.rlock) do
        cd(env.tempdir) do
            try
                exprs = Meta.parseall(String(code))
                if exprs.head === :toplevel && !isempty(exprs.args)
                    lastexpr = exprs.args[end]
                    for ex in exprs.args[1:end-1]
                        Base.eval(env.mod, ex)
                    end
                    val = Base.eval(env.mod, lastexpr)
                    isassignment = lastexpr isa Expr && (
                        lastexpr.head === :(=) ||
                        lastexpr.head === :const ||
                        lastexpr.head === :global ||
                        lastexpr.head === :local ||
                        lastexpr.head === :function ||
                        lastexpr.head === :struct ||
                        lastexpr.head === :macro
                    )
                    if !isassignment && !isnothing(val)
                        println(repr(val))
                    end
                else
                    Base.eval(env.mod, exprs)
                end
                synclocals!(env)
            catch err
                stderrcontent *= sprint(showerror, err)
            end
        end
    end

    endtime = time()
    executiontime = endtime - starttime

    env.locals["_stdout"] = stdoutcontent
    env.locals["_stderr"] = stderrcontent

    return REPLResult(stdoutcontent, stderrcontent, copy(env.locals), executiontime)
end

function getcostsummary(::REPLEnv)
    throw(ErrorException("Cost tracking is not implemented for the REPL Environment."))
end
