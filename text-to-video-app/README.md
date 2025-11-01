# Text to Video Converter

A modern web application that transforms text into animated videos with customizable styles and effects.

## Features

### 🎨 Text Customization
- **Multi-line Text Support** - Create videos with multiple lines of text
- **Font Selection** - Choose from 7 different font families (Arial, Helvetica, Times New Roman, Courier New, Georgia, Verdana, Impact)
- **Font Size Control** - Adjust text size from 20px to 120px
- **Color Customization** - Full color picker for text and background colors

### 🎬 Animation Effects
- **Fade In** - Smooth fade-in animation
- **Slide In** - Text slides in from the right
- **Typewriter** - Character-by-character typing effect
- **Zoom In** - Text zooms from small to full size
- **None** - Static text without animation

### ⚙️ Video Settings
- **Duration Control** - Set video duration from 1 to 10 seconds
- **HD Resolution** - Videos are generated at 1280x720 (HD quality)
- **Real-time Preview** - See changes instantly on the canvas
- **WebM Export** - Download videos in WebM format

## Technology Stack

- **Next.js 16** - React framework with App Router
- **TypeScript** - Type-safe development
- **Tailwind CSS** - Modern, responsive styling
- **HTML5 Canvas API** - Video rendering and animation
- **MediaRecorder API** - Video capture and export

## Getting Started

### Prerequisites
- Node.js 18+ installed
- npm or yarn package manager

### Installation

1. Navigate to the project directory:
```bash
cd text-to-video-app
```

2. Install dependencies:
```bash
npm install
```

3. Run the development server:
```bash
npm run dev
```

4. Open [http://localhost:3000](http://localhost:3000) in your browser

### Build for Production

```bash
npm run build
npm start
```

## Usage

1. **Enter Your Text** - Type or paste your text in the text area (supports multi-line)
2. **Customize Appearance**:
   - Select a font family
   - Adjust font size using the slider
   - Choose text and background colors
3. **Choose Animation** - Select an animation effect from the dropdown
4. **Set Duration** - Adjust video duration using the slider
5. **Preview** - See real-time preview on the canvas
6. **Generate Video** - Click "Generate & Download Video" button
7. **Download** - Video will automatically download as a WebM file

## Tips for Best Results

- Use line breaks to create multi-line text
- Adjust font size for better readability
- Try different animations for various effects
- Longer duration = smoother animations
- High contrast colors work best (e.g., white text on dark background)

## Project Structure

```
text-to-video-app/
├── app/
│   ├── page.tsx          # Main application component
│   ├── layout.tsx        # Root layout with metadata
│   └── globals.css       # Global styles
├── public/               # Static assets
├── package.json          # Dependencies and scripts
├── tsconfig.json         # TypeScript configuration
├── tailwind.config.ts    # Tailwind CSS configuration
└── next.config.ts        # Next.js configuration
```

## How It Works

1. **Canvas Rendering** - Uses HTML5 Canvas API to draw text with custom styles
2. **Animation Loop** - Implements frame-by-frame animation at 30 FPS
3. **Video Recording** - Captures canvas stream using MediaRecorder API
4. **Export** - Converts recorded frames to WebM video format
5. **Download** - Triggers browser download of the generated video

## Browser Compatibility

- Chrome/Edge 85+
- Firefox 78+
- Safari 14.1+
- Opera 71+

Note: MediaRecorder API support required for video generation.

## Performance

- Video generation is done client-side (no server required)
- 30 FPS rendering for smooth animations
- Optimized for HD resolution (1280x720)
- Real-time preview with minimal lag

## Future Enhancements

Potential features for future versions:
- Multiple text segments with different timings
- Background images and gradients
- More animation effects (bounce, rotate, etc.)
- Audio/music integration
- MP4 export option
- Video templates
- Text effects (shadow, outline, glow)

## License

This project is open source and available under the MIT License.

## Author

Built with ❤️ using Next.js and modern web technologies.
