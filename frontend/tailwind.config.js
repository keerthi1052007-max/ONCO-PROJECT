/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'brand': {
          900: '#1e3a8a',
          500: '#3b82f6',
          100: '#dbeafe',
        },
        'accent': {
          500: '#8b5cf6',
          100: '#ede9fe',
        }
      }
    },
  },
  plugins: [],
}
