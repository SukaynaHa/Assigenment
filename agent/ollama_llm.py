"""Ollama LLM integration for DSPy."""
import requests
import json
from typing import Optional, List, Dict, Any
import dspy


class OllamaLLM(dspy.LM):
    """Simple Ollama LLM wrapper for DSPy."""
    
    def __init__(self, model: str = "phi3.5", base_url: str = "http://localhost:11434", **kwargs):
        super().__init__(model=model)
        self.base_url = base_url
        self._check_availability()
    
    def _check_availability(self) -> bool:
        """Check if Ollama is running and model is available."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m["name"] for m in models]
                if any(self.model in name for name in model_names):
                    print(f"Ollama connected: {self.model}")
                    return True
                else:
                    raise Exception(f"Model '{self.model}' not found in Ollama. Run: ollama pull {self.model}")
        except requests.exceptions.ConnectionError:
            raise Exception("Ollama is not running. Please start Ollama or install from: https://ollama.com")
        except Exception as e:
            raise Exception(f"Error connecting to Ollama: {e}")
    
    def basic_request(self, prompt: str, **kwargs) -> dict:
        """DSPy required method for basic requests."""
        try:
            # Use chat API with system prompt for better instruction following
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a SQL expert for Northwind database. CRITICAL RULES:\n1. Table 'Order Details' has a SPACE - use [Order Details] or \"Order Details\"\n2. Quantity and UnitPrice are ONLY in [Order Details], NOT in Orders\n3. Return ONLY the SQL query, no markdown code blocks\n4. Example: SELECT * FROM Orders o JOIN [Order Details] od ON o.OrderID = od.OrderID"
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "stream": False
                },
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                return {"choices": [{"text": result["message"]["content"]}]}
            else:
                raise Exception(f"Ollama API error: {response.status_code} - {response.text}")
                
        except Exception as e:
            raise Exception(f"Failed to get LLM response from Ollama: {e}")
    
    def __call__(self, prompt: str = None, messages: List = None, **kwargs):
        """Generate completion from Ollama - DSPy compatible."""
        if messages:
            # Handle messages format
            prompt = "\n".join([m.get("content", "") for m in messages])
        elif not prompt:
            raise ValueError("Either prompt or messages must be provided")
            
        response = self.basic_request(prompt, **kwargs)
        return [choice["text"] for choice in response["choices"]]
