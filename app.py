
import requests
import os
from google.colab import userdata
from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from serpapi.google_search import GoogleSearch
from langchain.agents import create_agent
import gradio as gr

# Configure API Keys in environment
os.environ["TAVILY_API_KEY"] = userdata.get("TAVILY_API_KEY")

google_gemini_api = userdata.get("GEMINI_API_KEY")
model = init_chat_model(
    "google_genai:gemini-3.5-flash-lite", # Updated to recommended gemini-2.5-flash-lite model
    api_key=google_gemini_api
)

# Define the Tavily tool
destination_research_tool = TavilySearch(
    max_results=5,
    search_depth="advanced"
)

@tool
def search_flights(origin: str, destination: str, date: str) -> list:
    """Search for flights using SerpAPI Google Flights. Date should be in YYYY-MM-DD format like '2026-12-15'."""
    params = {
        "engine": "google_flights",
        "currency": "INR",
        "type": "2",
        "outbound_date": date,
        "arrival_id": destination,
        "departure_id": origin,
        "api_key": userdata.get("SERP_API_KEY")
    }
    results = GoogleSearch(params).get_dict()
    return results

system_prompt = """You are a TravelBuddy assistant that helps travelers plan trips.
You have access to these tools:
- destination_research_tool: Research attractions, culture, and travel tips
- search_flights: Find flight options (use IATA codes: HYD=Hyderabad, GOI=Goa, BOM=Mumbai, DEL=Delhi, BLR=Bangalore)

Help the traveler by researching destinations and finding flights.
Present results in a clean, readable format with clear sections.
Don't use markdown format."""

agent = create_agent(
    model=model,
    tools=[destination_research_tool, search_flights],
    system_prompt=system_prompt
)

user_query = """I want to visit Goa from Hyderabad on 2026-12-15. Show me top attractions and flight options"""
response = agent.invoke({
    "messages": [
        {"role": "user", "content": user_query}
    ]
})
print(response["messages"][-1].content)
#gradio

def travel_buddy_interface(origin, destination, date):
    # Formulate query based on inputs
    query = f"I want to visit {destination} from {origin} on {date}. Show me top attractions and flight options"

    try:
        # Run the LangChain agent designed in the previous cell
        res = agent.invoke({
            "messages": [{"role": "user", "content": query}]
        })

        # Extract response content safely
        last_msg = res["messages"][-1].content

        # Standardize formatting to a clean string
        if isinstance(last_msg, list):
            text_parts = []
            for block in last_msg:
                if isinstance(block, dict) and block.get('type') == 'text':
                    text_parts.append(block.get('text', ''))
                elif isinstance(block, str):
                    text_parts.append(block)
            return "\n".join(text_parts)
        else:
            return str(last_msg)

    except Exception as e:
        return f"An error occurred while running the travel agent: {str(e)}"

# Design the simple user interface layout
with gr.Blocks() as demo:
    gr.Markdown("# ✈️ TravelBuddy Agent Search")
    gr.Markdown("Enter details below to search for flights and research destination attractions simultaneously.")

    with gr.Row():
        origin_input = gr.Textbox(label="Departure City (e.g. Hyderabad)", value="Hyderabad")
        dest_input = gr.Textbox(label="Destination City (e.g. Goa)", value="Goa")
        date_input = gr.Textbox(label="Departure Date (YYYY-MM-DD)", value="2026-12-15")

    search_btn = gr.Button("Find Flights & Research Attractions", variant="primary")
    output_text = gr.Textbox(label="Agent Response Output", lines=15, max_lines=30)

    search_btn.click(
        fn=travel_buddy_interface,
        inputs=[origin_input, dest_input, date_input],
        outputs=output_text
    )

# Launch application and create a public link shareable directly from Colab
demo.launch(share=True)
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "10000")),
        share=False
    )
