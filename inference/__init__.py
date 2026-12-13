"""Response collection: run an LLM over the MCQ benchmarks and record, for every item, the
log-probability it assigns to each answer option.

Output layout (one file per model and benchmark, so runs are resumable and parallel-safe):

    runs/<benchmark>/responses/<model>.json   {item_id: {option_logprobs, answer, correct, ...}}
    runs/<benchmark>/meta/<model>.json        accuracy, mean option-letter mass, wall time, ...
"""
