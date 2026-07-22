import os
from dotenv import load_dotenv
from openai import OpenAI
import os
from openai import AzureOpenAI
 
load_dotenv()
 
# Note: we use the plain OpenAI() client here, NOT AzureOpenAI().
# Azure's newer v1 API surface (needed for reasoning models like gpt-5.4
# and the Responses API) is accessed by pointing the standard client at
# a special Azure base_url -- no api_version needed with this surface.
endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
 
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    api_version=os.getenv("api_version"))

 
DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]  # deployment name, NOT model name
 
 
def ask(system_prompt: str, user_prompt: str) -> str:
    """Send a system + user prompt to the model and return the reply text."""
    response = client.responses.create(
        model=DEPLOYMENT,
        input=[
            {"role": "developer", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        reasoning={"effort": "low"},
    )
    return response.output_text