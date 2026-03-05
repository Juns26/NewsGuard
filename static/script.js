document.getElementById('url-form').addEventListener('submit', async (e) => {
    e.preventDefault();

    const urlInput = document.getElementById('news-url');
    const analyzeBtn = document.getElementById('analyze-btn');
    const loader = document.getElementById('loader');
    const resultWrapper = document.getElementById('result-wrapper');

    // UI Elements
    const resultBadge = document.getElementById('result-badge');
    const resultTitle = document.getElementById('result-title');
    const confidenceText = document.getElementById('confidence-text');
    const confidenceFill = document.getElementById('confidence-fill');
    const articleTitle = document.getElementById('article-title');
    const articleSummary = document.getElementById('article-summary');
    const wordCountVal = document.getElementById('word-count-val');
    const relatedNewsList = document.getElementById('related-news-list');

    const url = urlInput.value.trim();
    if (!url) return;

    // Loading State
    analyzeBtn.disabled = true;
    analyzeBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Processing...';

    resultWrapper.classList.add('hidden');
    loader.classList.remove('hidden');

    // Clear previous list
    relatedNewsList.innerHTML = '';

    try {
        const response = await fetch('/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url: url })
        });

        const data = await response.json();

        if (response.ok) {
            const isFake = data.result.toLowerCase() === 'fake';

            // Populate Status
            resultTitle.textContent = isFake ? "Misinformation Detected" : "Verified Source";
            resultBadge.className = `badge ${isFake ? 'fake' : 'valid'}`;
            resultBadge.textContent = isFake ? 'UNRELIABLE / FAKE' : 'LIKELY REAL';

            // Confidence Animation & Render
            const confPercentage = (data.confidence * 100).toFixed(1);

            // Reset width to 0 for cool CSS transistion
            confidenceFill.style.width = '0%';

            setTimeout(() => {
                confidenceText.textContent = `${confPercentage}%`;
                confidenceFill.style.width = `${confPercentage}%`;
                // dynamically generate gradient via inline JS depending on fake or not
                confidenceFill.className = `progress-fill ${isFake ? 'fake' : 'valid'}`;
            }, 100);

            // Summary Block
            articleTitle.textContent = data.title || 'Untitled Article';
            articleSummary.innerHTML = `<strong>Transformer Summary:</strong> ${data.summary || 'Summary could not be generated.'}`;
            wordCountVal.textContent = data.word_count || 0;

            // Related Articles dynamically mapped
            if (data.related_articles && data.related_articles.length > 0) {
                data.related_articles.forEach((item) => {
                    const li = document.createElement('li');
                    li.innerHTML = `
                         <a href="${item.url}" target="_blank" rel="noopener noreferrer">${item.title}</a>
                         <div class="source"><i class="fa-solid fa-satellite-dish"></i> ${item.source}</div>
                    `;
                    relatedNewsList.appendChild(li);
                });
            } else {
                relatedNewsList.innerHTML = '<li><span style="color:#64748b;font-size:0.9rem;">No similar recent perspectives found</span></li>';
            }

        } else {
            throw new Error(data.error || 'Failed to analyze the article pipeline.');
        }

    } catch (error) {
        resultTitle.textContent = "Extraction Error";
        resultBadge.className = "badge fake";
        resultBadge.textContent = "FATAL";
        articleTitle.textContent = "Transformer failed to run properly on URL.";
        articleSummary.textContent = String(error.message);
        confidenceText.textContent = "ERR";
        confidenceFill.style.width = "0%";
    } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = '<i class="fa-solid fa-bolt"></i> Analyze';
        loader.classList.add('hidden');
        resultWrapper.classList.remove('hidden');
    }
});
