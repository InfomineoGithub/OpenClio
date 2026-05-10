import os
import openclio as clio
from sentence_transformers import SentenceTransformer
from openclio.gemini_llm import GeminiVLLMWrapper



def main():
    print("Loading Gemini Wrapper...")
    llm = GeminiVLLMWrapper(model_name="gemini-2.5-flash", max_workers=2)
    
    print("Loading Embedding Model...")
    embeddingModel = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
    
    print("Fetching Example Data...")
    data = clio.getExampleData()
    data = data[:100]

    
    outputDirectory = "output"
    outputWebsitePath = "/clioResults"

    print("Running Clio...")
    clio.runClio(
        facets=clio.mainFacets, 
        llm=llm, 
        embeddingModel=embeddingModel, 
        data=data, 
        outputDirectory=outputDirectory, 
        htmlRoot=outputWebsitePath
    )
    print("Finished! Check the output directory.")

if __name__ == "__main__":
    main()