import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const isProduction = process.env.NODE_ENV === 'production';

const ALLOWED_AUDIO_MIME_TYPES = new Set([
  'audio/wav',
  'audio/x-wav',
  'audio/wave',
  'audio/mpeg',
  'audio/mp3',
  'audio/webm',
  'audio/ogg',
  'audio/mp4',
  'audio/aac',
  'audio/flac',
]);

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('MISSING_API_KEY');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function startServer() {
  const app = express();

  app.use(express.json({ limit: '25mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok' });
  });

  app.post('/api/analyze-emotion', async (req, res) => {
    try {
      const { audioBase64, mimeType, acousticSummary, sourceLabel } = req.body ?? {};

      if (typeof audioBase64 !== 'string' || audioBase64.length < 32) {
        res.status(400).json({ error: 'Valid base64-encoded audio data is required.' });
        return;
      }

      const normalizedMime =
        typeof mimeType === 'string' ? mimeType.split(';')[0].trim().toLowerCase() : 'audio/wav';

      if (!ALLOWED_AUDIO_MIME_TYPES.has(normalizedMime)) {
        res.status(400).json({
          error: `Unsupported audio MIME type "${normalizedMime}". Please upload WAV, MP3, OGG, FLAC, M4A, or WebM audio.`,
        });
        return;
      }

      const ai = getGeminiClient();

      const featureContext =
        acousticSummary && typeof acousticSummary === 'object'
          ? JSON.stringify(acousticSummary)
          : 'Not provided';

      const promptText = `Analyze the attached audio recording for Speech Emotion Recognition (SER) across exactly these five target emotion classes: Happy, Sad, Angry, Neutral, Fearful.

Source label: ${typeof sourceLabel === 'string' ? sourceLabel.slice(0, 120) : 'Audio recording'}
Extracted DSP acoustic metrics (from client-side signal processing): ${featureContext}

Instructions:
1. Listen closely to vocal prosody, pitch contour (F0), energy dynamics, speaking rate, voice quality/tremor, spectral brightness, and lexical content (if spoken words are present).
2. Classify the primary emotion strictly as one of: "Happy", "Sad", "Angry", "Neutral", or "Fearful".
3. Return a probability distribution across all 5 emotion classes ("Happy", "Sad", "Angry", "Neutral", "Fearful") whose percentages sum to 100.
4. Provide a concise transcript of what was spoken, or "[Non-verbal acoustic probe]" if the signal contains synthesized tones or no intelligible speech.
5. Provide 4 concise acoustic vocal cue observations tying MFCC/spectral character, pitch (F0), RMS energy, and frequency variation to your prediction.
6. Provide a clear 2-sentence clinical prosodic summary.`;

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: {
          parts: [
            {
              inlineData: {
                mimeType: normalizedMime,
                data: audioBase64,
              },
            },
            { text: promptText },
          ],
        },
        config: {
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              predictedEmotion: {
                type: Type.STRING,
                description: 'Must be one of: Happy, Sad, Angry, Neutral, Fearful',
              },
              confidence: {
                type: Type.NUMBER,
                description: 'Confidence percentage between 0 and 100 matching the predictedEmotion probability',
              },
              probabilities: {
                type: Type.ARRAY,
                description: 'Probabilities for all 5 classes: Happy, Sad, Angry, Neutral, Fearful summing to 100',
                items: {
                  type: Type.OBJECT,
                  properties: {
                    emotion: { type: Type.STRING },
                    probability: { type: Type.NUMBER },
                  },
                  required: ['emotion', 'probability'],
                },
              },
              transcript: {
                type: Type.STRING,
                description: 'Speech transcript or acoustic probe description',
              },
              summary: {
                type: Type.STRING,
                description: 'Two-sentence clinical prosodic analysis summary',
              },
              vocalCues: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    feature: { type: Type.STRING },
                    observation: { type: Type.STRING },
                    impact: { type: Type.STRING },
                  },
                  required: ['feature', 'observation', 'impact'],
                },
              },
            },
            required: [
              'predictedEmotion',
              'confidence',
              'probabilities',
              'transcript',
              'summary',
              'vocalCues',
            ],
          },
        },
      });

      const rawText = (response.text ?? '').trim();
      if (!rawText) {
        res.status(502).json({ error: 'Model returned an empty response for this audio sample.' });
        return;
      }

      const parsed = JSON.parse(rawText);
      const validEmotions = ['Happy', 'Sad', 'Angry', 'Neutral', 'Fearful'] as const;

      // Normalize probabilities cleanly across all 5 classes
      const probMap = new Map<string, number>();
      if (Array.isArray(parsed.probabilities)) {
        for (const item of parsed.probabilities) {
          if (item && typeof item.emotion === 'string' && typeof item.probability === 'number') {
            probMap.set(item.emotion.toLowerCase(), Math.max(0, item.probability));
          }
        }
      }

      let rawList = validEmotions.map((emotion) => ({
        emotion,
        probability: probMap.get(emotion.toLowerCase()) ?? 0,
      }));
      const total = rawList.reduce((acc, item) => acc + item.probability, 0);
      if (total > 0) {
        rawList = rawList.map((item) => ({
          emotion: item.emotion,
          probability: Number(((item.probability / total) * 100).toFixed(1)),
        }));
      }

      const topClass = rawList.reduce((best, curr) =>
        curr.probability > best.probability ? curr : best
      );

      const predictedEmotion = validEmotions.includes(parsed.predictedEmotion)
        ? parsed.predictedEmotion
        : topClass.emotion;

      res.json({
        predictedEmotion,
        confidence:
          typeof parsed.confidence === 'number' && parsed.confidence > 0
            ? Number(Math.min(100, parsed.confidence).toFixed(1))
            : topClass.probability,
        probabilities: rawList.sort((a, b) => b.probability - a.probability),
        transcript: typeof parsed.transcript === 'string' ? parsed.transcript : '',
        summary: typeof parsed.summary === 'string' ? parsed.summary : '',
        vocalCues: Array.isArray(parsed.vocalCues) ? parsed.vocalCues.slice(0, 5) : [],
      });
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Unexpected analysis error.';
      if (message === 'MISSING_API_KEY') {
        res.status(500).json({
          error:
            'GEMINI_API_KEY is not configured on the server. Add your API key in Settings > Secrets to enable AI speech emotion inference.',
        });
        return;
      }
      const status =
        typeof (err as { status?: number })?.status === 'number'
          ? (err as { status: number }).status
          : 500;
      if (status === 403 || message.includes('API_KEY_INVALID') || message.includes('PERMISSION_DENIED')) {
        res.status(403).json({
          error:
            'Authentication failed with the Gemini API. Please verify your API key in Settings > Secrets.',
        });
        return;
      }
      if (status === 429 || message.includes('RESOURCE_EXHAUSTED')) {
        res.status(429).json({
          error:
            'Rate limit or quota reached for the Gemini API. Please retry shortly or check your API quota in Settings > Secrets.',
        });
        return;
      }
      console.error('[analyze-emotion] Error:', err);
      res.status(500).json({ error: `Speech emotion analysis failed: ${message}` });
    }
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('/{*splat}', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ProsodyLab server listening on http://localhost:${PORT}`);
  });
}

startServer();
