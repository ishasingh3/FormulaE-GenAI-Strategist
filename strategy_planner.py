import os
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI # Using ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.memory import ConversationBufferMemory # For memory

# Load environment variables from .env file
load_dotenv()

class StrategyPlannerAgent:
    """
    The Strategy Planner Agent uses an LLM to generate racing tactics
    based on the data interpretation and predicts trade-offs.
    It incorporates memory to maintain context across planning iterations.
    """
    def __init__(self, model_name="gpt-4o"): # Default model to gpt-4o for OpenAI
        """
        Initializes the StrategyPlannerAgent with an LLM and conversation memory.

        Args:
            model_name (str): The name of the OpenAI model to use.
        """
        try:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment variables. Please set it in your .env file.")
            
            self.llm = ChatOpenAI(model=model_name, api_key=api_key, temperature=0.7) # Higher temperature for creativity in strategies
            self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
            print(f"StrategyPlannerAgent initialized with OpenAI model: {model_name}")
        except Exception as e:
            print(f"Error initializing OpenAI model for StrategyPlannerAgent: {e}")
            self.llm = None

        # Define the prompt template for the strategy planner agent
        # It includes a placeholder for chat history to enable memory
        self.prompt_template = PromptTemplate.from_template(
            """
            You are a seasoned Formula E race strategist. Your goal is to propose 2-3 distinct
            racing strategies for the upcoming laps based on the current data interpretation.
            For each strategy, predict the key trade-offs, especially regarding energy usage,
            tire wear, and potential lap time impact.

            Current Race Situation (from Data Interpreter):
            {data_interpretation}

            Chat History (for context):
            {chat_history}

            Consider the following aspects for your strategies:
            - Aggressive push vs. conservative energy management
            - Tire degradation management
            - Overtaking opportunities vs. defensive driving
            - Impact of current weather/track conditions

            Propose 2-3 strategies, clearly outlining each with its predicted pros and cons.
            Format your output clearly, for example:
            Strategy 1: [Name of Strategy]
            Pros: [List pros]
            Cons: [List cons]
            Predicted Impact: [e.g., "Slightly faster lap times, but higher tire degradation"]

            Strategy 2: ...
            """
        )
        self.output_parser = StrOutputParser()

    def generate_strategies(self, data_interpretation: str):
        """
        Generates racing strategies based on the provided data interpretation.

        Args:
            data_interpretation (str): The summary and anomalies from the Data Interpreter Agent.

        Returns:
            str: A human-readable list of proposed strategies with trade-offs.
        """
        if self.llm is None:
            return "LLM not initialized. Cannot generate strategies."

        # Create a LangChain chain with memory
        chain = (
            RunnablePassthrough.assign(
                chat_history=lambda x: self.memory.load_memory_variables({})["chat_history"]
            )
            | self.prompt_template
            | self.llm
            | self.output_parser
        )

        try:
            # Invoke the chain
            response = chain.invoke({
                "data_interpretation": data_interpretation,
            })
            # Save the current interaction to memory
            self.memory.save_context(
                {"input": data_interpretation},
                {"output": response}
            )
            return response
        except Exception as e:
            print(f"Error during LLM strategy generation: {e}")
            return f"Failed to generate strategies due to an internal error: {e}"

# Example usage (for testing)
if __name__ == "__main__":
    # Ensure you have a .env file with OPENAI_API_KEY set
    # and data/dummy_telemetry.csv generated.

    from utils.data_ingest import TelemetryIngest
    from agents.data_interpreter import DataInterpreterAgent

    # Initialize data ingest
    ingest = TelemetryIngest()
    last_5_laps_data = ingest.get_last_n_laps(n_laps=5)

    if not last_5_laps_data.empty:
        # Initialize the data interpreter agent
        interpreter = DataInterpreterAgent()
        interpretation = interpreter.interpret_data(last_5_laps_data, num_laps_to_interpret=5)
        print("\n--- Data Interpreter's Summary (for Strategy Planner) ---")
        print(interpretation)

        # Initialize the strategy planner agent
        planner = StrategyPlannerAgent()

        # Generate strategies
        print("\n--- Generating Racing Strategies ---")
        strategies = planner.generate_strategies(interpretation)
        print("\nProposed Strategies:")
        print(strategies)
    else:
        print("No data available to generate strategies. Please check data/dummy_telemetry.csv.")
