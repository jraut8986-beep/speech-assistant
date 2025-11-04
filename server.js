import express from "express";
import cors from "cors";
import bodyParser from "body-parser";
import dotenv from "dotenv";
import { HfInference } from "@huggingface/inference";

dotenv.config();
const app = express();
app.use(cors());
app.use(bodyParser.json());

// Initialize Hugging Face client
const hf = new HfInference(process.env.HF_TOKEN);

// ✅ Route 1 — Generate a speech based on topic and key points
app.post("/api/generate-speech", (req, res) => {
  const { topic, keyPoints } = req.body;

  const speech = `
    Good morning everyone,
    Today I'd like to talk about ${topic}.
    ${keyPoints ? "Here are some key points: " + keyPoints : ""}
    Thank you for your attention.
  `;
  
  res.json({ speech });
});

// ✅ Route 2 — Summarize or rewrite a speech using Hugging Face
app.post("/api/summarize", async (req, res) => {
  const { text } = req.body;

  try {
    const result = await hf.summarization({
      model: "facebook/bart-large-cnn", // free summarization model
      inputs: text,
    });

    // Handle both possible response formats
    const summary =
      Array.isArray(result) && result[0]?.summary_text
        ? result[0].summary_text
        : result.summary_text || "No summary generated.";

    res.json({ summary });
  } catch (err) {
    console.error(
      "🔴 Hugging Face API Error:",
      err.response ? err.response.data : err.message
    );
    res.status(500).json({ error: "Summarization failed" });
  }
});

// ✅ Start the server
const PORT = process.env.PORT || 5050;
app.listen(PORT, () =>
  console.log(`🚀 Server running on http://localhost:${PORT}`)
);