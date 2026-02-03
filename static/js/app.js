document.addEventListener('DOMContentLoaded', function() {
    // Form submission handler
    document.getElementById('loanForm').addEventListener('submit', async function(e) {
        e.preventDefault();

        // Show loading state
        const submitBtn = document.getElementById('submit-btn');
        submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span> Processing...';
        submitBtn.disabled = true;

        // Collect form data
        const formData = {
            tab: 'classification',
            income: document.getElementById('income').value,
            amount: document.getElementById('loan_amount').value,
            cibil: document.getElementById('cibil_score').value,
            term: document.getElementById('loan_term').value,
            education: document.getElementById('education').value,
            employed: document.getElementById('employed').value
        };

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(formData)
            });

            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const result = await response.json();

            // Update UI with results
            const resultEl = document.getElementById('classification-value');
            resultEl.textContent = result.status;
            resultEl.className = `result-value ${result.status === 'Approved' ? 'approved' : 'rejected'}`;

            document.getElementById('classification-confidence').textContent = `Confidence: ${result.confidence}%`;
            document.getElementById('classification-meter').style.width = `${result.confidence}%`;
            document.getElementById('classification-result').style.display = 'block';

        } catch (error) {
            console.error('Error:', error);
            alert('Error processing your request. Please try again.');
        } finally {
            // Reset button state
            submitBtn.innerHTML = '<i class="fas fa-rocket me-2"></i>Check Eligibility';
            submitBtn.disabled = false;
        }
    });
});