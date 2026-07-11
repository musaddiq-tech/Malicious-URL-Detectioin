document.addEventListener('DOMContentLoaded', () => {
    const scanForm = document.getElementById('url-scan-form');
    const urlInput = document.getElementById('url-input');
    const scanButton = document.getElementById('scan-button');
    const loader = document.getElementById('loader');
    const resultCard = document.getElementById('result-card');
    
    // Result elements
    const resultStatus = document.getElementById('result-status');
    const resultIconContainer = document.getElementById('result-icon-container');
    const scannedUrl = document.getElementById('scanned-url');
    const threatCategory = document.getElementById('threat-category');
    const confidencePercentage = document.getElementById('confidence-percentage');
    const confidenceBar = document.getElementById('confidence-bar');

    scanForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const urlToScan = urlInput.value.trim();
        
        // Basic frontend validation match with backend
        if (!urlToScan || urlToScan.length < 4 || urlToScan.includes(' ')) {
            alert('Please enter a valid URL (no spaces, minimum 4 characters).');
            return;
        }

        // 1. Reset state & Show Loader
        resultCard.classList.add('hidden');
        resultCard.classList.remove('safe', 'malicious');
        loader.classList.remove('hidden');
        
        // Disable button to prevent double submission
        scanButton.disabled = true;
        
        try {
            // 2. Perform Asynchronous POST request to Flask
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ url: urlToScan })
            });

            const data = await response.json();

            // 3. Process API Response
            if (response.ok && data.status === 'success') {
                displayResult(data);
            } else {
                // Display error message from server
                alert(data.message || 'An error occurred while processing the URL scan request.');
            }
        } catch (error) {
            console.error('Request Error:', error);
            alert('Could not connect to the ML prediction server. Ensure Flask app.py is running.');
        } finally {
            // 4. Hide Loader & Re-enable buttons
            loader.classList.add('hidden');
            scanButton.disabled = false;
        }
    });

    /**
     * Renders prediction output on the screen and updates UI classes.
     * @param {Object} data API response payload
     */
    function displayResult(data) {
        // Set basic values
        scannedUrl.textContent = data.url;
        threatCategory.textContent = data.category;
        confidencePercentage.textContent = `${data.confidence}%`;
        
        // Update states based on Safe vs Malicious
        if (data.prediction === 'Safe') {
            resultStatus.textContent = 'Safe (Benign)';
            resultCard.classList.add('safe');
            
            // Set Shield Check Icon
            resultIconContainer.innerHTML = '<i class="fa-solid fa-shield-halved"></i>';
        } else {
            resultStatus.textContent = 'Malicious Threat Detected';
            resultCard.classList.add('malicious');
            
            // Set Warning Icon
            resultIconContainer.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i>';
        }

        // Animate the confidence progress bar width
        confidenceBar.style.width = '0%';
        
        // Display result card
        resultCard.classList.remove('hidden');
        
        // Trigger width animation on next frame
        requestAnimationFrame(() => {
            confidenceBar.style.width = `${data.confidence}%`;
        });
    }
});
