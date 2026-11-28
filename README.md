# NOVA AI
**Think. Learn. Create.** — an AI assistant product by NovaTech.

## Current status
This repository contains the first responsive chat-interface prototype:
- Mobile-first ChatGPT-style layout
- New-chat interaction
- Prompt suggestion cards
- Responsive sidebar and message composer

**Important:** This is currently a frontend prototype. It does not yet connect to an AI model, save conversations, or provide real model-generated answers.

## Run
Open `index.html` in a browser, or serve this folder with any static web server.

## Planned architecture
- Frontend: HTML, CSS and JavaScript
- Backend: Python API server
- AI: connect a suitable hosted model through the backend
- Data: add authentication and conversation storage later

## Security
Never put API keys, passwords, or service-role secrets in browser JavaScript or commit them to Git. Keep secrets in backend environment variables. Add rate limits and usage controls before opening AI access to users.

## Roadmap
1. Chat interface foundation
2. Secure backend and real AI responses
3. Conversation history and accounts
4. File/image understanding and AI study tools
5. Voice and carefully permissioned tools

NOVA will initially use existing AI models and services. Training a competitive foundation model from scratch requires substantial data, compute, research, and funding; it is not part of this first prototype.