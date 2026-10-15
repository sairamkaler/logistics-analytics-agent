import argparse
import logging
import sys
import os
import uvicorn
from pathlib import Path
from dotenv import load_dotenv
from mcp_common.logging_config import configure_logging
from mcp_common.config import CommonConfig, RagConfig
from rag_server.utils import create_qdrant_client
from rag_server.utils import create_retriever, create_app

#################################################################
#1. Configure Logging
#################################################################
load_dotenv()
root_directory = Path(__file__).resolve().parent.parent
log_file = root_directory / "logs" / "rag_server.log"
configure_logging(log_file)
logger = logging.getLogger(__name__)
"""
#################################################################
# 2. Test Helper
#################################################################
def run_test_query(retriever, query: str, top_k: int) -> None:
    #Run one search and print the results, without starting the server.
    result = retriever.search(query, top_k=top_k)

    print(f"\nQUERY : {query}")
    print(f"REASON: {result['reason']}")

    for rank, chunk in enumerate(result["chunks"], start=1):
        print(f"\n#{rank}  score={chunk['rerank_score']:.3f}  "
              f"{chunk['source_file']}")
        print(f"    {chunk['text'][:200]}...")
"""
#################################################################
#2. Loading Configuration and Building the Server.
#################################################################
if __name__ == "__main__":

     # to delete
     parser = argparse.ArgumentParser(description="RAG server")
     parser.add_argument("--query", help="Run one test search and exit")
     parser.add_argument("--top-k", type=int, default=5)
     args = parser.parse_args()

     #Configuration
     common_config = CommonConfig(service_name="rag-server")
     rag_config = RagConfig()

    # Qdrant
     qdrant_client = create_qdrant_client(rag_config)
    
    # Retriever
     retriever = create_retriever(config=rag_config,qdrant_client=qdrant_client)
     
     """
     # Test mode: search once and exit
     if args.query:
        run_test_query(retriever, args.query, args.top_k)
        raise SystemExit(0)
     """
     

    # Application
     app = create_app(retriever=retriever,config=common_config)

    # Server
     host = "0.0.0.0"
     port = int(os.getenv("PORT", "8001"))

     uvicorn.run(app,host=host,port=port)


