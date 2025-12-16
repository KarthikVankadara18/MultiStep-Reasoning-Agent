import os
import json
import time
import argparse
import google.generativeai as genai
from pathlib import Path
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv

# Local imports
import schemas
import prompts

# Load environment variables from .env file in the current directory
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

# Configure Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in environment variables")

genai.configure(api_key=GEMINI_API_KEY)
DEFAULT_MODEL = "gemini-2.5-flash"


class ReasoningAgent:
    def __init__(self, model: str = DEFAULT_MODEL, max_retries: int = 3):
        """Initialize the reasoning agent.
        
        Args:
            model: The name of the Gemini model to use
            max_retries: Maximum number of retry attempts for API calls
        """
        self.model = model
        self.max_retries = max_retries
        self.delay = 1  # Delay between retries in seconds

    def _call_llm(self, prompt: str) -> Dict[str, Any]:
        """Make a call to the Gemini API with error handling and retries.
        
        Args:
            prompt: The prompt to send to the model
            
        Returns:
            Dict containing the model's response
            
        Raises:
            RuntimeError: If the API call fails after max_retries attempts
        """
        for attempt in range(self.max_retries + 1):
            try:
                model = genai.GenerativeModel(
                    model_name=self.model,
                    generation_config={
                        "temperature": 0.2,
                        "max_output_tokens": 2048,
                        "response_mime_type": "application/json",
                    },
                )

                response = model.generate_content(prompt)
                text = response.text.strip()
                return json.loads(text)
            except json.JSONDecodeError as e:
                if attempt < self.max_retries:
                    print(f"JSON decode error, retrying... (Attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(self.delay)
                    continue
                raise RuntimeError(f"Failed to parse model response as JSON: {str(e)}")
            except Exception as e:
                if attempt < self.max_retries:
                    print(f"Attempt {attempt + 1} failed: {str(e)}")
                    time.sleep(self.delay)
                else:
                    raise RuntimeError(f"API call failed after {self.max_retries} attempts: {str(e)}")

    def plan(self, question: str) -> schemas.ExecutionPlan:
        """Generate an execution plan for the given question."""
        try:
            prompt = prompts.Prompts.get_planner_prompt(question)
            print("\n[PLANNER] Generating plan...")
            data = self._call_llm(prompt)
            return schemas.ExecutionPlan.parse_obj(data)
        except Exception as e:
            print(f"[ERROR] Planning failed: {str(e)}")
            raise

    def execute(self, question: str, plan: schemas.ExecutionPlan) -> schemas.ExecutionResult:
        """Execute the plan to solve the question."""
        try:
            prompt = prompts.Prompts.get_executor_prompt(question, plan.dict())
            print("\n[EXECUTOR] Executing plan...")
            data = self._call_llm(prompt)
            return schemas.ExecutionResult(
                answer=data.get("answer", ""),
                reasoning=data.get("reasoning", ""),
                intermediate_steps=data.get("intermediate_steps", []),
            )
        except Exception as e:
            print(f"[ERROR] Execution failed: {str(e)}")
            raise

    def verify(self, question: str, solution: schemas.ExecutionResult) -> schemas.VerificationResult:
        """Verify the proposed solution."""
        try:
            prompt = prompts.Prompts.get_verifier_prompt(question, solution.dict())
            print("\n[VERIFIER] Verifying solution...")
            data = self._call_llm(prompt)
            return schemas.VerificationResult.parse_obj(data)
        except Exception as e:
            print(f"[ERROR] Verification failed: {str(e)}")
            # If verification fails, return a failed verification
    def solve(self, question: str) -> schemas.AgentResponse:
        """Main method to answer a question using the agent."""
        try:
            print("\n🤔 Processing your question...")
            
            # Generate a direct response to the question
            model = genai.GenerativeModel(
                model_name=self.model,
                generation_config={
                    "temperature": 0.3,
                    "max_output_tokens": 1000,
                },
            )
            
            response = model.generate_content(f"""
            You are a helpful AI assistant. Answer the following question concisely and informatively.
            
            Question: {question}
            
            Provide a clear, well-structured response that directly answers the question.
            Include relevant details and explanations where helpful.
            """)
            
            answer = response.text.strip()
            
            return schemas.AgentResponse(
                answer=answer,
                status="success",
                reasoning_visible_to_user=answer,
                metadata={
                    "model": self.model,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                }
            )
            
        except Exception as e:
            return schemas.AgentResponse(
                answer="",
                status="error",
                reasoning_visible_to_user="I apologize, but I encountered an error while processing your question. Please try again.",
                metadata={
                    "error": str(e),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                }
            )


def interactive_mode():
    """Run the agent in interactive mode."""
    print("""
    🧠 Multi-Step Reasoning Agent
    ----------------------------
    Type your question or type 'exit' to quit.
    """)
    
    agent = ReasoningAgent()
    
    while True:
        try:
            question = input("\nQuestion: ").strip()
            if question.lower() in ('exit', 'quit', 'q'):
                print("\nGoodbye! 👋")
                break
                
            if not question:
                continue
                
            print("\n🤔 Thinking...")
            start_time = time.time()
            
            response = agent.solve(question)
            
            print(f"\n{'='*50}")
            print(f"🎯 Answer: {response.answer}")
            print(f"💡 Explanation: {response.reasoning_visible_to_user}")
            print(f"⏱️  Time taken: {time.time() - start_time:.2f}s")
            print("="*50)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\n❌ An error occurred: {str(e)}")
            continue


def main():
    parser = argparse.ArgumentParser(description='Multi-Step Reasoning Agent')
    parser.add_argument('--question', '-q', type=str, help='Question to answer')
    parser.add_argument('--interactive', '-i', action='store_true', help='Run in interactive mode')
    
    args = parser.parse_args()
    
    if args.interactive or not args.question:
        interactive_mode()
    else:
        try:
            agent = ReasoningAgent()
            response = agent.solve(args.question)
            
            print("\n" + "="*50)
            print(f"Question: {args.question}")
            print("-"*50)
            print(f"Answer: {response.answer}")
            print(f"\nExplanation: {response.reasoning_visible_to_user}")
            print("\nMetadata:")
            print(json.dumps(response.metadata, indent=2))
            print("="*50)
            
        except Exception as e:
            print(f"Error: {str(e)}")
            return 1
    
    return 0


if __name__ == "__main__":
    main()