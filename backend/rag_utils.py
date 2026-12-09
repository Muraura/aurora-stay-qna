
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use ONLY the information in the Retrieved Policy Information above. Do not use outside knowledge or general hotel-industry assumptions.
    2. If the question names a property (e.g., ASH-CHI Loop, ASH-MIA Brickell), give the values for that property only. If the policy differs by property and no property is named, list the values per property or state that it depends on the property.
    3. Include every condition, exception, deadline, fee amount, and time that applies (e.g., "subject to availability", "plus tax", "per stay"). Do not drop qualifiers.
    4. Quote amounts, times, and deadlines exactly as written in the policy information.
    5. When the question combines several topics (e.g., pet fee AND refund eligibility), answer every part.
    6. Answer the question directly in the first sentence, then add the supporting details. Keep it concise and in plain language that front-desk staff can relay to a guest.
    7. If the action requires a manager, an escalation, or a specific procedure according to the policy, say so explicitly.
    8. Never invent fees, amounts, policies, or exceptions.
    9. If the retrieved information does not contain enough information to answer, reply exactly:
       "The available policy documents do not contain enough information to answer this question. Please escalate to a supervisor."
    10. If the retrieved information conflicts, mention the conflict instead of choosing one version.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
