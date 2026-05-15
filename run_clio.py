import os
import openclio as clio
from openclio.logger import logger
from sentence_transformers import SentenceTransformer
from openclio.gemini_llm import GeminiVLLMWrapper

#  import the TOML parser
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

def main():
    logger.info("Loading Configuration...")
    with open("config.toml", "rb") as f:
        config = tomllib.load(f)

    logger.info("Loading Gemini Wrapper...")
    llm = GeminiVLLMWrapper()
    
    logger.info("Loading Embedding Model...")
    embedding_model = config["embedding"]["model_name"]
    embeddingModel = SentenceTransformer(embedding_model)
    
    logger.info("Fetching Example Data...")
    data = clio.getExampleData()
    
    # Safely apply the data limit from the config
    data_limit = config["data"].get("limit", 0)
    if data_limit > 0:
        data = data[:data_limit]
        logger.info(f"Data limited to first {data_limit} records.")
    else:
        logger.info(f"Processing all {len(data)} records.")

    outputDirectory = config["output"]["directory"]
    outputWebsitePath = config["output"]["website_path"]

    logger.info("Running Clio...")
    clio.runClio(
        facets=clio.mainFacets, 
        llm=llm, 
        embeddingModel=embeddingModel, 
        data=data, 
        outputDirectory=outputDirectory, 
        htmlRoot=outputWebsitePath
    )
    logger.info("Finished! Check the output directory.")

if __name__ == "__main__":
    main()