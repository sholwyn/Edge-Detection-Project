"use client";

import { useState, useRef, useEffect } from "react";

type AnimationType = "fade" | "slide" | "typewriter" | "zoom" | "none";

interface VideoSettings {
  text: string;
  fontSize: number;
  fontFamily: string;
  textColor: string;
  backgroundColor: string;
  animation: AnimationType;
  duration: number;
}

export default function Home() {
  const [settings, setSettings] = useState<VideoSettings>({
    text: "Hello World!\nWelcome to Text-to-Video Converter",
    fontSize: 48,
    fontFamily: "Arial",
    textColor: "#ffffff",
    backgroundColor: "#1a1a2e",
    animation: "fade",
    duration: 3,
  });

  const [isGenerating, setIsGenerating] = useState(false);
  const [progress, setProgress] = useState(0);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    drawPreview();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings]);

  const drawPreview = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Clear canvas
    ctx.fillStyle = settings.backgroundColor;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Set text properties
    ctx.fillStyle = settings.textColor;
    ctx.font = `${settings.fontSize}px ${settings.fontFamily}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    // Draw text (split by lines)
    const lines = settings.text.split("\n");
    const lineHeight = settings.fontSize * 1.2;
    const startY = canvas.height / 2 - ((lines.length - 1) * lineHeight) / 2;

    lines.forEach((line, index) => {
      ctx.fillText(line, canvas.width / 2, startY + index * lineHeight);
    });
  };

  const animateCanvas = (
    ctx: CanvasRenderingContext2D,
    canvas: HTMLCanvasElement,
    progress: number
  ) => {
    // Clear canvas
    ctx.fillStyle = settings.backgroundColor;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Set text properties
    ctx.fillStyle = settings.textColor;
    ctx.font = `${settings.fontSize}px ${settings.fontFamily}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    const lines = settings.text.split("\n");
    const lineHeight = settings.fontSize * 1.2;
    const startY = canvas.height / 2 - ((lines.length - 1) * lineHeight) / 2;

    switch (settings.animation) {
      case "fade":
        ctx.globalAlpha = progress;
        lines.forEach((line, index) => {
          ctx.fillText(line, canvas.width / 2, startY + index * lineHeight);
        });
        ctx.globalAlpha = 1;
        break;

      case "slide":
        const slideX = canvas.width / 2 + (1 - progress) * canvas.width;
        lines.forEach((line, index) => {
          ctx.fillText(line, slideX, startY + index * lineHeight);
        });
        break;

      case "zoom":
        const scale = progress;
        ctx.save();
        ctx.translate(canvas.width / 2, canvas.height / 2);
        ctx.scale(scale, scale);
        ctx.translate(-canvas.width / 2, -canvas.height / 2);
        lines.forEach((line, index) => {
          ctx.fillText(line, canvas.width / 2, startY + index * lineHeight);
        });
        ctx.restore();
        break;

      case "typewriter":
        const totalChars = settings.text.length;
        const charsToShow = Math.floor(totalChars * progress);
        let charCount = 0;
        lines.forEach((line, index) => {
          let displayLine = "";
          for (let i = 0; i < line.length; i++) {
            if (charCount < charsToShow) {
              displayLine += line[i];
              charCount++;
            }
          }
          charCount++; // Account for newline
          ctx.fillText(displayLine, canvas.width / 2, startY + index * lineHeight);
        });
        break;

      case "none":
      default:
        lines.forEach((line, index) => {
          ctx.fillText(line, canvas.width / 2, startY + index * lineHeight);
        });
        break;
    }
  };

  const generateVideo = async () => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    setIsGenerating(true);
    setProgress(0);
    chunksRef.current = [];

    const stream = canvas.captureStream(30); // 30 FPS
    const mediaRecorder = new MediaRecorder(stream, {
      mimeType: "video/webm;codecs=vp9",
    });

    mediaRecorderRef.current = mediaRecorder;

    mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) {
        chunksRef.current.push(event.data);
      }
    };

    mediaRecorder.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: "video/webm" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `text-video-${Date.now()}.webm`;
      a.click();
      URL.revokeObjectURL(url);
      setIsGenerating(false);
      setProgress(0);
    };

    mediaRecorder.start();

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const fps = 30;
    const totalFrames = settings.duration * fps;
    let currentFrame = 0;

    const animate = () => {
      if (currentFrame >= totalFrames) {
        mediaRecorder.stop();
        return;
      }

      const progress = currentFrame / totalFrames;
      animateCanvas(ctx, canvas, progress);

      setProgress(Math.round(progress * 100));
      currentFrame++;
      setTimeout(animate, 1000 / fps);
    };

    animate();
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 text-white">
      <div className="container mx-auto px-4 py-8">
        <header className="text-center mb-8">
          <h1 className="text-5xl font-bold mb-2 bg-gradient-to-r from-purple-400 to-pink-400 bg-clip-text text-transparent">
            Text to Video Converter
          </h1>
          <p className="text-gray-300">Transform your text into animated videos</p>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Left Panel - Settings */}
          <div className="space-y-6">
            <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-6 shadow-2xl">
              <h2 className="text-2xl font-semibold mb-4">Text Content</h2>
              <textarea
                value={settings.text}
                onChange={(e) => setSettings({ ...settings, text: e.target.value })}
                className="w-full h-32 bg-white/5 border border-white/20 rounded-lg p-4 text-white placeholder-gray-400 focus:outline-none focus:ring-2 focus:ring-purple-500"
                placeholder="Enter your text here..."
              />
              <p className="text-sm text-gray-400 mt-2">
                {settings.text.length} characters
              </p>
            </div>

            <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-6 shadow-2xl">
              <h2 className="text-2xl font-semibold mb-4">Customization</h2>
              
              <div className="space-y-4">
                <div>
                  <label className="block text-sm font-medium mb-2">Font Family</label>
                  <select
                    value={settings.fontFamily}
                    onChange={(e) => setSettings({ ...settings, fontFamily: e.target.value })}
                    className="w-full bg-white/5 border border-white/20 rounded-lg p-3 text-white focus:outline-none focus:ring-2 focus:ring-purple-500"
                  >
                    <option value="Arial">Arial</option>
                    <option value="Helvetica">Helvetica</option>
                    <option value="Times New Roman">Times New Roman</option>
                    <option value="Courier New">Courier New</option>
                    <option value="Georgia">Georgia</option>
                    <option value="Verdana">Verdana</option>
                    <option value="Impact">Impact</option>
                  </select>
                </div>

                <div>
                  <label className="block text-sm font-medium mb-2">
                    Font Size: {settings.fontSize}px
                  </label>
                  <input
                    type="range"
                    min="20"
                    max="120"
                    value={settings.fontSize}
                    onChange={(e) => setSettings({ ...settings, fontSize: parseInt(e.target.value) })}
                    className="w-full accent-purple-500"
                  />
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="block text-sm font-medium mb-2">Text Color</label>
                    <input
                      type="color"
                      value={settings.textColor}
                      onChange={(e) => setSettings({ ...settings, textColor: e.target.value })}
                      className="w-full h-12 bg-white/5 border border-white/20 rounded-lg cursor-pointer"
                    />
                  </div>
                  <div>
                    <label className="block text-sm font-medium mb-2">Background</label>
                    <input
                      type="color"
                      value={settings.backgroundColor}
                      onChange={(e) => setSettings({ ...settings, backgroundColor: e.target.value })}
                      className="w-full h-12 bg-white/5 border border-white/20 rounded-lg cursor-pointer"
                    />
                  </div>
                </div>

                <div>
                  <label className="block text-sm font-medium mb-2">Animation Effect</label>
                  <select
                    value={settings.animation}
                    onChange={(e) => setSettings({ ...settings, animation: e.target.value as AnimationType })}
                    className="w-full bg-white/5 border border-white/20 rounded-lg p-3 text-white focus:outline-none focus:ring-2 focus:ring-purple-500"
                  >
                    <option value="none">None</option>
                    <option value="fade">Fade In</option>
                    <option value="slide">Slide In</option>
                    <option value="typewriter">Typewriter</option>
                    <option value="zoom">Zoom In</option>
                  </select>
                </div>

                <div>
                  <label className="block text-sm font-medium mb-2">
                    Duration: {settings.duration}s
                  </label>
                  <input
                    type="range"
                    min="1"
                    max="10"
                    step="0.5"
                    value={settings.duration}
                    onChange={(e) => setSettings({ ...settings, duration: parseFloat(e.target.value) })}
                    className="w-full accent-purple-500"
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Right Panel - Preview and Export */}
          <div className="space-y-6">
            <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-6 shadow-2xl">
              <h2 className="text-2xl font-semibold mb-4">Preview</h2>
              <div className="relative">
                <canvas
                  ref={canvasRef}
                  width={1280}
                  height={720}
                  className="w-full rounded-lg shadow-lg border border-white/20"
                />
                {isGenerating && (
                  <div className="absolute inset-0 bg-black/50 backdrop-blur-sm rounded-lg flex items-center justify-center">
                    <div className="text-center">
                      <div className="w-16 h-16 border-4 border-purple-500 border-t-transparent rounded-full animate-spin mx-auto mb-4"></div>
                      <p className="text-xl font-semibold">Generating Video...</p>
                      <p className="text-lg mt-2">{progress}%</p>
                    </div>
                  </div>
                )}
              </div>
              <p className="text-sm text-gray-400 mt-2">Resolution: 1280x720 (HD)</p>
            </div>

            <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-6 shadow-2xl">
              <h2 className="text-2xl font-semibold mb-4">Export Video</h2>
              <button
                onClick={generateVideo}
                disabled={isGenerating || !settings.text.trim()}
                className="w-full bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 disabled:from-gray-500 disabled:to-gray-600 disabled:cursor-not-allowed text-white font-semibold py-4 px-6 rounded-lg transition-all duration-200 transform hover:scale-105 disabled:hover:scale-100 shadow-lg"
              >
                {isGenerating ? "Generating..." : "Generate & Download Video"}
              </button>
              <p className="text-sm text-gray-400 mt-4">
                Video will be downloaded as WebM format. Duration: {settings.duration}s
              </p>
            </div>

            <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-6 shadow-2xl">
              <h2 className="text-xl font-semibold mb-3">Tips</h2>
              <ul className="space-y-2 text-sm text-gray-300">
                <li>• Use line breaks to create multi-line text</li>
                <li>• Adjust font size for better readability</li>
                <li>• Try different animations for various effects</li>
                <li>• Longer duration = smoother animations</li>
                <li>• High contrast colors work best</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
