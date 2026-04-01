import pandas as pd
from llama_index.llms.openai import OpenAI
from llama_index.core.evaluation import CorrectnessEvaluator
import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

llm = OpenAI(model="gpt-4o")
evaluator = CorrectnessEvaluator(llm=llm)

data_path = "../results/inference_result"
eval_data_path = "../results/eval_result"

Path(eval_data_path).mkdir(parents=True, exist_ok=True)

for fname in ["qa_inferenced", "qa_models_inferenced"]:
    eval_df = pd.read_csv(f"{data_path}/{fname}.csv")

    results = eval_df.apply(
        lambda row: evaluator.evaluate(
            query=row["question"],
            response=row["answer_llm"],
            reference=row["answer"]
        ),
        axis=1
    )

    eval_df["score"] = results.apply(lambda x: getattr(x, "score", None))
    eval_df["feedback"] = results.apply(lambda x: getattr(x, "feedback", None))

    eval_df.to_csv(f"{eval_data_path}/{fname}_eval.csv", index=False)
