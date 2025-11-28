"""SQLite database access tool for Northwind database."""
import sqlite3
import os
from typing import Dict, List, Any, Optional


class SQLiteTool:
    """Tool for interacting with SQLite database."""
    
    def __init__(self, db_path: str = "data/northwind.sqlite"):
        self.db_path = db_path
        if not os.path.exists(db_path):
            raise FileNotFoundError(f"Database not found at {db_path}")
    
    def get_schema(self) -> Dict[str, List[Dict[str, str]]]:
        """Get database schema information."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get all tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        tables = [row[0] for row in cursor.fetchall()]
        
        schema = {}
        for table in tables:
            # Quote table name to handle spaces
            cursor.execute(f"PRAGMA table_info([{table}]);")
            columns = [
                {"name": col[1], "type": col[2], "nullable": not col[3], "pk": bool(col[5])}
                for col in cursor.fetchall()
            ]
            schema[table] = columns
        
        conn.close()
        return schema
    
    def execute_query(self, sql: str) -> Dict[str, Any]:
        """
        Execute SQL query and return results with metadata.
        
        Returns:
            Dict with keys: success, data, columns, error, tables_used
        """
        result = {
            "success": False,
            "data": [],
            "columns": [],
            "error": None,
            "tables_used": []
        }
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute(sql)
            
            # Get column names
            if cursor.description:
                result["columns"] = [desc[0] for desc in cursor.description]
                result["data"] = cursor.fetchall()
            
            conn.commit()
            conn.close()
            
            # Extract table names from SQL
            result["tables_used"] = self._extract_tables(sql)
            result["success"] = True
            
        except Exception as e:
            result["error"] = str(e)
        
        return result
    
    def _extract_tables(self, sql: str) -> List[str]:
        """Extract table names from SQL query."""
        sql_upper = sql.upper()
        tables = []
        
        # Common Northwind tables
        known_tables = [
            "Orders", "Order Details", "Products", "Customers", 
            "Categories", "Suppliers", "Employees", "Shippers",
            "orders", "order_items", "products", "customers"
        ]
        
        for table in known_tables:
            # Check both with and without quotes
            if table in sql or table.upper() in sql_upper or f'"{table}"' in sql:
                # Normalize to canonical names
                if table.lower() == "order_items" or table == "Order Details":
                    if "Order Details" not in tables:
                        tables.append("Order Details")
                elif table.lower() in ["orders"]:
                    if "Orders" not in tables:
                        tables.append("Orders")
                elif table.lower() in ["products"]:
                    if "Products" not in tables:
                        tables.append("Products")
                elif table.lower() in ["customers"]:
                    if "Customers" not in tables:
                        tables.append("Customers")
                elif table not in tables and table[0].isupper():
                    tables.append(table)
        
        return list(set(tables))
    
    def get_sample_data(self, table: str, limit: int = 5) -> List[tuple]:
        """Get sample rows from a table."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM {table} LIMIT {limit};")
            data = cursor.fetchall()
            conn.close()
            return data
        except Exception:
            return []
    
    def validate_sql(self, sql: str) -> tuple[bool, Optional[str]]:
        """
        Validate SQL without executing it.
        
        Returns:
            (is_valid, error_message)
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            # Use EXPLAIN to validate without executing
            cursor.execute(f"EXPLAIN {sql}")
            conn.close()
            return True, None
        except Exception as e:
            return False, str(e)
