from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from pydantic import BaseModel, Field
from typing import Optional

load_dotenv()


# Define the structured output schema using Pydantic
class WeatherResponse(BaseModel):
    """Structured response for weather/temperature queries."""
    city: str = Field(description="The name of the city")
    temperature: Optional[str] = Field(description="The current temperature with units (e.g., '25°C' or '77°F')")
    conditions: Optional[str] = Field(description="Weather conditions (e.g., 'sunny', 'cloudy', 'rainy')")
    summary: str = Field(description="A brief summary of the weather information")


@tool
def get_city_temperature(city: str) -> str:
    """Get the current temperature of a city by searching the web.
    
    Args:
        city: The name of the city to get the temperature for.
    """
    # Initialize Tavily search tool
    search = TavilySearchResults(max_results=3)
    
    # Search for current temperature
    query = f"current temperature in {city} today"
    results = search.invoke(query)
    
    # Extract and return search results
    if results:
        return f"Search results for temperature in {city}: {results}"
    return f"Could not find temperature information for {city}"

# Initialize the language model
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

# Create a structured output LLM using with_structured_output
structured_llm = llm.with_structured_output(WeatherResponse)

# Tools to be used by the agent (don't call them with ())
tools = [get_city_temperature]

# Create the agent using LangChain's create_agent
agent = create_agent(llm, tools)


def main():
    print("Hello from langgraphcourse!")

    # Example 1: Using the agent to get raw search results
    print("\n--- Agent Result (Raw) ---")
    result = agent.invoke(
        {"messages": [HumanMessage(content="What is the current temperature of Pune?")]}
    )
    for message in result["messages"]:
        print(f"{message.type}: {message.content}")

    # Example 2: Using structured output for a clean response
    print("\n--- Structured Output ---")
    # First get the weather data using the tool
    weather_data = get_city_temperature.invoke("Pune")

    # Then use the structured LLM to parse and format the response
    structured_response = structured_llm.invoke(
        f"Based on this weather data, provide a structured response: {weather_data}"
    )

    print(f"City: {structured_response.city}")
    print(f"Temperature: {structured_response.temperature}")
    print(f"Conditions: {structured_response.conditions}")
    print(f"Summary: {structured_response.summary}")

if __name__ == "__main__":
    main()
