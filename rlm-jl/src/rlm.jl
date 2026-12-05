const ContextJSONType = Union{Dict{String, Any}, Vector{Any}}
const ContextVarType  = Union{Vector{String}, String, Dict{String, String}, ContextJSONType}

abstract type RLM end

function completion(::RLM, prompt; kwargs...)
    error("completion(rlm, prompt; kwargs...) is not implemented for this RLM subtype")
end

function costsummary(::RLM)::Dict{String, Float64}
    error("costsummary(rlm) is not implemented for this RLM subtype")
end

function reset!(::RLM)
    error("reset!(rlm) is not implemented for this RLM subtype")
end

function formatprompt(prompt)::String
    if prompt isa AbstractString
        return String(prompt)
    elseif prompt isa AbstractVector
        return join(
            [
                msg isa AbstractDict ?
                    "$(get(msg, "role", get(msg, :role, "user"))): $(get(msg, "content", get(msg, :content, "")))" :
                    string(msg)
                for msg in prompt
            ],
            "\n\n",
        )
    elseif prompt isa AbstractDict
        return JSON3.write(prompt)
    else
        return string(prompt)
    end
end

struct SubRLM <: RLM
    modelpath::String
    ngpulayers::Int
    extraargs::Cmd

    function SubRLM(
        modelpath::AbstractString;
        ngpulayers::Int = -1,
        extraargs::Cmd = ``,
    )
        path = String(modelpath)
        isfile(path) || throw(ArgumentError("GGUF model file not found: $(path)"))
        return new(path, ngpulayers, extraargs)
    end
end

const DEFAULT_LLAMA_CLI = expanduser("~/Agency/llama.cpp/build/bin/llama-cli")

function buildllamacmd(rlm::SubRLM, renderedprompt::AbstractString)::Cmd
    clipath = hasfield(typeof(rlm), :llamaclipath) && !isempty(rlm.llamaclipath) ?
              expanduser(rlm.llamaclipath) : DEFAULT_LLAMA_CLI
    isfile(clipath) || error("llama-cli binary not found at $(clipath)")

    baseargs = [
        clipath,
        "-m", rlm.modelpath,
        "-p", String(renderedprompt),
        "-ngl", string(rlm.ngpulayers),
        "--no-display-prompt",
    ]

    cmd = Cmd(baseargs)
    if !isempty(rlm.extraargs.exec)
        cmd = `$cmd $(rlm.extraargs)`
    end
    return cmd
end

function completion(rlm::SubRLM, prompt; timeoutsec::Int = 300)::String
    try
        rendered = formatprompt(prompt)
        cmd = buildllamacmd(rlm, rendered)

        outbuf = IOBuffer()
        errbuf = IOBuffer()
        proc = run(pipeline(cmd; stdout = outbuf, stderr = errbuf); wait = false)

        deadline = time() + timeoutsec
        while process_running(proc)
            if time() > deadline
                kill(proc)
                error("LlamaCpp completion timed out after $(timeoutsec)s")
            end
            sleep(0.05)
        end

        stdout_str = String(take!(outbuf))
        stderr_str = String(take!(errbuf))

        if !success(proc)
            error("llama-cli exited with status $(proc.exitcode): $(strip(stderr_str))")
        end

        return strip(stdout_str)
    catch err
        return "Error making LLM query: $(sprint(showerror, err))"
    end
end

function costsummary(::SubRLM)::Dict{String, Float64}
    throw(ErrorException("Cost tracking is not implemented for the Sub-RLM."))
end

function reset!(::SubRLM)
    throw(ErrorException("Reset is not implemented for the Sub-RLM."))
end
