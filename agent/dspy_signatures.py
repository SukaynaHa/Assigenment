"""DSPy signatures and modules for the hybrid agent."""
import dspy
from typing import Literal

# Import and configure Ollama LLM
from .ollama_llm import OllamaLLM

# Initialize Ollama with Gemma3 (phi3.5 crashes)
lm = OllamaLLM(model="gemma3:1b")

# Configure DSPy
dspy.settings.configure(lm=lm)


class RouteQuery(dspy.Signature):
    """Classify query into route type: rag, sql, or hybrid."""
    
    question = dspy.InputField(desc="The user's question")
    route = dspy.OutputField(
        desc="One of: 'rag' (doc-only), 'sql' (db-only), or 'hybrid' (needs both docs and db)"
    )


class ExtractConstraints(dspy.Signature):
    """Extract date ranges, categories, and KPI formulas from question and docs."""
    
    question = dspy.InputField(desc="The user's question")
    doc_context = dspy.InputField(desc="Relevant document chunks")
    constraints = dspy.OutputField(
        desc="JSON with keys: date_range (start/end), categories, kpi_formula, entities"
    )


class GenerateSQL(dspy.Signature):
    """Generate SQLite query from natural language question and constraints.
    CRITICAL: Use exact table names from schema:
    - Orders (not orders)
    - "Order Details" or [Order Details] (has space, needs quotes)
    - Products, Customers, Categories
    IMPORTANT: Quantity and UnitPrice are in "Order Details" table, NOT in Orders!
    """
    
    question = dspy.InputField(desc="The user's question")
    constraints = dspy.InputField(desc="Extracted constraints (dates, categories, formulas)")
    schema = dspy.InputField(desc="Database schema with tables and columns. Use EXACT table names!")
    sql = dspy.OutputField(desc="Valid SQLite query using EXACT table names from schema. Use [Order Details] for the order details table.")


class RepairSQL(dspy.Signature):
    """Fix SQL query based on error message."""
    
    original_sql = dspy.InputField(desc="The SQL that failed")
    error_message = dspy.InputField(desc="Error from database")
    schema = dspy.InputField(desc="Database schema")
    repaired_sql = dspy.OutputField(desc="Fixed SQL query")


class SynthesizeAnswer(dspy.Signature):
    """
    Synthesize final answer from SQL results and docs, matching required format.
    """
    
    question = dspy.InputField(desc="Original question")
    format_hint = dspy.InputField(desc="Expected output format (int, float, list, dict)")
    sql_results = dspy.InputField(desc="Results from SQL query (if any)")
    doc_context = dspy.InputField(desc="Relevant document chunks (if any)")
    answer = dspy.OutputField(desc="Final answer matching format_hint exactly")
    explanation = dspy.OutputField(desc="Brief 1-2 sentence explanation")


class RouterModule(dspy.Module):
    """DSPy module for query routing with optimization support."""
    
    def __init__(self):
        super().__init__()
        self.route = dspy.ChainOfThought(RouteQuery)
    
    def forward(self, question: str) -> str:
        """Route question to rag, sql, or hybrid."""
        q_lower = question.lower()
        
        # Force RAG ONLY for pure policy questions (no data calculation)
        if 'according to' in q_lower and 'policy' in q_lower and 'return' in q_lower:
            return 'rag'
        
        result = self.route(question=question)
        route = result.route.lower().strip()
        
        # Normalize route
        if 'hybrid' in route or 'both' in route:
            return 'hybrid'
        elif 'sql' in route or 'database' in route or 'db' in route:
            return 'sql'
        else:
            return 'rag'


class NLToSQLModule(dspy.Module):
    """DSPy module for NL to SQL generation with optimization support."""
    
    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(GenerateSQL)
    
    def forward(self, question: str, constraints: str, schema: str) -> str:
        """Generate SQL from natural language."""
        result = self.generate(
            question=question,
            constraints=constraints,
            schema=schema
        )
        # Clean up SQL: remove markdown code blocks
        sql = result.sql.strip()
        sql = sql.replace('```sql', '').replace('```sqlite', '').replace('```', '').strip()
        # Fix table names: OrderDetails -> "Order Details"
        sql = sql.replace('OrderDetails', '"Order Details"')
        sql = sql.replace('Order_Details', '"Order Details"')
        sql = sql.replace('order_details', '"Order Details"')
        return sql


class SynthesizerModule(dspy.Module):
    """DSPy module for answer synthesis with optimization support."""
    
    def __init__(self):
        super().__init__()
        self.synthesize = dspy.ChainOfThought(SynthesizeAnswer)
    
    def forward(self, question: str, format_hint: str, 
                sql_results: str, doc_context: str) -> tuple[str, str]:
        """Synthesize final answer and explanation."""
        result = self.synthesize(
            question=question,
            format_hint=format_hint,
            sql_results=sql_results,
            doc_context=doc_context
        )
        return result.answer, result.explanation
