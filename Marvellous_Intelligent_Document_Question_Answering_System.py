"""Compatibility entry point for the original project.
Run: streamlit run Marvellous_Intelligent_Document_Question_Answering_System.py
Start the FastAPI service with start_backend.bat first.
Original implementation is retained in legacy/.
"""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name("app.py")),run_name="__main__")
