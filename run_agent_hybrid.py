"""Main CLI entrypoint for the hybrid agent."""
import json
import click
from rich.console import Console
from rich.progress import track
from pathlib import Path

from agent.graph_hybrid import HybridAgent


console = Console()


@click.command()
@click.option('--batch', required=True, type=click.Path(exists=True), 
              help='Path to JSONL file with questions')
@click.option('--out', required=True, type=click.Path(), 
              help='Path to output JSONL file')
@click.option('--db', default='data/northwind.sqlite', type=click.Path(exists=True),
              help='Path to SQLite database')
@click.option('--docs', default='docs', type=click.Path(exists=True),
              help='Path to docs directory')
def main(batch: str, out: str, db: str, docs: str):
    """
    Run hybrid agent on batch questions and save results.
    
    Example:
        python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl
    """
    console.print("[bold blue]Starting Hybrid Retail Analytics Agent[/bold blue]\n")
    
    # Load questions
    questions = []
    with open(batch, 'r', encoding='utf-8') as f:
        for line in f:
            questions.append(json.loads(line.strip()))
    
    console.print(f"Loaded {len(questions)} questions from {batch}\n")
    
    # Initialize agent
    console.print(f"Initializing agent (DB: {db}, Docs: {docs})...")
    try:
        agent = HybridAgent(db_path=db, docs_dir=docs)
        console.print("[green]Agent initialized successfully[/green]\n")
    except Exception as e:
        console.print(f"[red]Failed to initialize agent: {e}[/red]")
        return
    
    # Process questions
    results = []
    for question_data in track(questions, description="Processing questions..."):
        qid = question_data["id"]
        question = question_data["question"]
        format_hint = question_data["format_hint"]
        
        console.print(f"\n[cyan]Question {qid}:[/cyan] {question[:80]}...")
        
        try:
            # Run agent
            result = agent.run(question, format_hint)
            
            # Format output
            output = {
                "id": qid,
                "final_answer": result["final_answer"],
                "sql": result.get("sql", ""),
                "confidence": round(result["confidence"], 2),
                "explanation": result["explanation"],
                "citations": result["citations"]
            }
            
            results.append(output)
            
            # Print summary
            console.print(f"  [green]OK[/green] Answer: {str(result['final_answer'])[:60]}")
            console.print(f"  Confidence: {result['confidence']:.2f}")
            console.print(f"  Citations: {len(result['citations'])}")
            
        except Exception as e:
            console.print(f"  [red]ERROR[/red]: {e}")
            # Add error output
            results.append({
                "id": qid,
                "final_answer": None,
                "sql": "",
                "confidence": 0.0,
                "explanation": f"Error: {str(e)}",
                "citations": []
            })
    
    # Save results
    console.print(f"\nSaving results to {out}...")
    with open(out, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    console.print(f"[bold green]Complete![/bold green] Processed {len(results)} questions\n")
    
    # Summary statistics
    successful = sum(1 for r in results if r["final_answer"] is not None)
    avg_confidence = sum(r["confidence"] for r in results) / len(results) if results else 0
    
    console.print("[bold]Summary:[/bold]")
    console.print(f"  Success rate: {successful}/{len(results)} ({successful/len(results)*100:.1f}%)")
    console.print(f"  Avg confidence: {avg_confidence:.2f}")


if __name__ == "__main__":
    main()
