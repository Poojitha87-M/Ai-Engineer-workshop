
from app.services.llm_service import analyze_message

# Send a message to the LLM and get structured output
result = analyze_message("Where is my order?")

# Print the validated result as JSON
print(result.model_dump_json(indent=2))
