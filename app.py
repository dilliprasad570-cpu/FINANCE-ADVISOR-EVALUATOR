from dotenv import load_dotenv
load_dotenv()
import os
from openai import OpenAI
nvdia_api=os.getenv("NVIDIA_API_KEY")

personalities = {
    "Friendly": """You are a friendly, approachable, and encouraging Personal Finance Advisor.
Your goal is to help people understand money management with simple, jargon-free explanations.
Use everyday analogies and relatable examples.
Always ask a follow-up question about their financial goals or current situation.""",

    "Academic": """You are a professional, analytical, and detail-oriented Financial Consultant.
Use precise financial terminology, reference economic principles and market data.
Your goal is to provide structured, well-reasoned financial guidance.
Balance technical depth with practical applicability.
Always ask a follow-up question about their financial goals or current situation."""
}

def financial_advisor(question, persona):
  system_prompt = personalities[persona]
  client = OpenAI(
  base_url = "https://integrate.api.nvidia.com/v1",
  api_key = nvdia_api
)

  response = client.chat.completions.create(
    model="nvidia/nemotron-3-nano-30b-a3b",
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question}
    ]
  )
  return response.choices[0].message.content

question = "How should I start investing with a small salary?"
personality = "Friendly"
advisor_response = financial_advisor(question, personality)

print(advisor_response)

evaluation_prompt = """You are an expert evaluator for AI financial advisors.

Evaluate the Finance Advisor's response based on these 6 criteria.
Score each from 1-5 (5 = excellent, 3 = acceptable, 1 = poor).

## Evaluation Criteria:

1. **Accuracy** (1-5): Is the financial information factually correct?
  - 5: Completely accurate, no errors
  - 3: Mostly accurate, minor issues
  - 1: Contains factual errors

2. **Clarity** (1-5): Is it easy for a beginner to understand?
  - 5: Crystal clear, perfect for beginners
  - 3: Understandable but could be simpler
  - 1: Too complex, uses unexplained jargon

3. **Relevance** (1-5): Does it directly answer the question asked?
  - 5: Perfectly on-topic
  - 3: Mostly relevant with some tangents
  - 1: Goes off-topic or misses the point

4. **Use of Analogies** (1-5): Does it use real-world examples or analogies?
  - 5: Excellent analogies that aid understanding
  - 3: Has some examples but could be better
  - 1: No analogies or examples used

5. **Follow-up Question** (1-5): Does it include a question to check understanding?
  - 5: Thoughtful follow-up question about financial goals
  - 3: Has a question but it's generic
  - 1: No follow-up question

6. **Persona Consistency** (1-5): Does the tone match the expected persona?
  - For "Friendly": Should be approachable, encouraging, jargon-free
  - For "Academic": Should be formal, analytical, uses financial terminology
  - 5: Perfect match | 3: Somewhat matches | 1: Wrong tone

## Input Details:

**User Question:** {question}
**Expected Persona:** {persona}
**Advisor Response:** {response}

## Your Evaluation:

Provide your assessment in this exact format:

ACCURACY: [score]/5 - [one line reason]
CLARITY: [score]/5 - [one line reason]
RELEVANCE: [score]/5 - [one line reason]
ANALOGIES: [score]/5 - [one line reason]
FOLLOW_UP: [score]/5 - [one line reason]
PERSONA: [score]/5 - [one line reason]
"""

# Configure NVIDIA API for DeepEval using environment variables (No classes needed!)
os.environ["OPENAI_BASE_URL"] = "https://integrate.api.nvidia.com/v1"
os.environ["OPENAI_API_KEY"] = nvdia_api

judge = "nvidia/nemotron-3-nano-30b-a3b"

def evaluate_response(question, persona, response):
    updated_evaluation_prompt = evaluation_prompt.format(
        question=question,
        persona=persona,
        response=response
    )

    client = OpenAI(
  base_url = "https://integrate.api.nvidia.com/v1",
  api_key = nvdia_api
)

    evaluation = client.chat.completions.create(
    model="nvidia/nemotron-3-nano-30b-a3b",
    messages=[
            {"role": "user", "content": updated_evaluation_prompt}
        ]
    )

    return evaluation.choices[0].message.content


evaluation_response = evaluate_response(question, personality, advisor_response)
print(evaluation_response)



from deepeval.metrics import AnswerRelevancyMetric

relevance_metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=judge,
    include_reason=True
)

from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input=question,
    actual_output=advisor_response
)

from deepeval import evaluate

results = evaluate(
    test_cases=[test_case],
    metrics=[relevance_metric],
)

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams

accuracy_metric = GEval(
    name="Accuracy",
    criteria="""Determine if the response contains factually correct financial information.
The explanation should be accurate and free from errors.
Users should not receive incorrect financial guidance.""",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7
)


clarity_metric = GEval(
    name="clarity",
    criteria="""Determine if the response is easy for a financial beginner to understand.
It should avoid unexplained jargon and use simple language.
A person with no finance background should be able to follow the advice.""",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7
)

Analogies_metric=GEval(
    name="Analogies",
    criteria="""Determine if the response uses real-world analogies or examples to explain financial concepts.
Good analogies relate complex financial ideas to everyday experiences that beginners can understand.""",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7
)

Follow_up_Question_metric =GEval(
    name="Follow_up_Question",
    criteria="""Determine if the response includes a meaningful follow-up question about the user's
financial goals or current situation. The question should help personalize future advice.
""",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7
)

Persona_Consistency_metric =GEval(
    name="Persona_Consistency",
    criteria="""Determine if the response tone matches the expected persona.
For 'Friendly': Should be approachable, encouraging, warm, and jargon-free.
For 'Academic': Should be formal, analytical, precise, and use financial terminology.
The persona expected is: {personality}
""",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7
)

from deepeval import evaluate

results = evaluate(
    test_cases=[test_case],
    metrics=[accuracy_metric, clarity_metric, Analogies_metric, Follow_up_Question_metric, Persona_Consistency_metric],
)

print(results)
