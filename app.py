"""Gradio chat over the Project_2 documentation."""

import gradio as gr

from rag_with_llamaindex_project_2.workflow import run_workflow


async def chat(message: str, history: list) -> str:
    return await run_workflow(message)


demo = gr.ChatInterface(
    fn=chat,
    title="RAG על תיעוד Project_2",
    description="שאלות על קבצי ה-md של Claude Code ו-Copilot בפרויקט expense-tracker",
    examples=[
        "איך מתקינים את המערכת?",
        "למה הסכומים נשמרים כ-Decimal?",
        "מה ההנחיות של Copilot לגבי בדיקות?",
        "תן לי רשימה של כל ההחלטות הטכניות שהתקבלו בפרויקט.",
        "אילו דברים סומנו כרגישים או לא לגעת בשבוע האחרון?",
        "אילו שינויים חשובים תיעד Copilot?",
    ],
)

if __name__ == "__main__":
    demo.launch()
