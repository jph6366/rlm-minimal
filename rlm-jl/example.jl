
include("./src/RLM.jl")
using .RLM
using Random

function buildsampledocument(; numfiller::Int = 12, targettoken::String = "AURORA-7742")
    Random.seed!(123)
    fillerchunks = String[]
    for i in 1:numfiller
        body = join(
            ["Section $(i) routine operational note with baseline throughput$(100 + i) units and nominal latency." for _ in 1:120],
            " ",
        )
        push!(fillerchunks, "### Routine Log $(i)\n$(body)")
    end

    findings = """
    ### Key Findings Report
    Project Code: $(targettoken)
    1. Primary bottleneck occurs during batch serialization when payload size exceeds 64 KB.
    2. Switching chunk overlap from 0 to 128 characters reduced boundary misses from 6.4% to 0.8%.
    3. Recommended production setting: chunk size = 4096 characters with 2 worker tasks.
    """

    insertpos = div(numfiller, 2) + 1
    sections = vcat(fillerchunks[1:insertpos], [findings], fillerchunks[(insertpos + 1):end])
    return join(sections, "\n\n")
end

# Optional offline fallback if the GGUF file isn't present yet
mutable struct OfflineMockRLM <: RLM.RLM
    turn::Int
end

OfflineMockRLM() = OfflineMockRLM(0)

function RLM.completion(rlm::OfflineMockRLM, prompt; kwargs...)::String
    rlm.turn += 1
    if rlm.turn == 1
        return """
        Let's locate the Key Findings Report in `context` and extract the findings.
        ```repl
        idx = findfirst("Key Findings Report", context)
        snippet = isnothing(idx) ? first(context, 2000) : context[first(idx):min(lastindex(context), first(idx) + 1500)]
        summary = llm_query("Summarize the project code, bottleneck, and key findings from this excerpt:\n" * snippet)
        println(summary)
        ```
        """
    else
        return "FINAL_VAR(summary)"
    end
end

ggufpath = expanduser("../../models/qwen1_5-7b-chat-q4_k_m.gguf")
doc = buildsampledocument()
query = "What are the project code, primary bottleneck, and key findings in this document?"

if isfile(ggufpath)
    println("Using GGUF model at: ", ggufpath)
    rlm = RLMRepl(
        modelpath = ggufpath,
        recursivemodelpath = ggufpath,
        ngpulayers = 32,
        extraargs = `-c 8192 -n 512`,
        maxiterations = 8,
    )
    answer = completion(rlm, doc, query)
    println("\n=== Final Answer ===\n", answer)
else
    @warn "Model file not found at $(ggufpath); running offline mock loop instead."
    mockrlm = RLMRepl(
        modelpath = @__FILE__, # placeholder path when supplying custom `llm`
        recursivemodelpath = @__FILE__,
        llm = OfflineMockRLM(),
        maxiterations = 4,
    )
    answer = completion(mockrlm, doc, query)
    println("\n=== Mock Final Answer ===\n", answer)
end
