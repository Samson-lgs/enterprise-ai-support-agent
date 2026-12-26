# Laptop demo on Windows

Start Docker Desktop with Linux containers and a recent Docker Compose v2. Use a trusted laptop. No separate Ollama installation, cloud account or API key is needed. Internet and several GB of free space are needed for the initial builds and model downloads. Allow time for CPU inference. Run once before presenting.

In PowerShell at the repository root run:

```powershell
.\demo.ps1
```

The script opens http://127.0.0.1:8501 after the UI health check. This is local development mode without login. Never forward the ports. Use invented data only. Stop any earlier stack using the same ports first.

## Two-minute walkthrough

1. Click **Check service status** if shown. Start a new conversation.
2. Save a short document as a text PDF with the sentence “The fictional Acorn help desk accepts laptop returns within 14 days with a receipt.”
3. Upload it and click **Index this PDF**. Wait for success.
4. Ask “According to the Acorn policy, how long do I have to return my laptop and what must I bring?” Check the answer against the PDF. Expect 14 days and a receipt.
5. Set Language to Tamil and Answer length to Brief. Save preferences. Ask “ரசீது இல்லாமல் திருப்பித் தர முடியுமா?” Compare the answer with the document.
6. Ask about a delivery fee the PDF never mentions. Check whether the agent acknowledges missing information.

Stop from the repository root with `.\demo.ps1 -Stop`. Named Docker volumes retain the model and app data. If startup fails, inspect Docker Desktop logs for support-recruiter, especially pull-model and rag-service. Check available memory and disk space. A healthy UI alone does not prove model inference works.
