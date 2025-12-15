
# test
$body = @{
    text = "Texto de teste para análise de IA"
    domain = "general"   # opcional dependendo do endpoint
} | ConvertTo-Json

$utf8Body = [System.Text.Encoding]::UTF8.GetBytes($body)





# Risk Evaluate (Government Level)
Invoke-RestMethod `
  -Uri "http://localhost:8000/ml/text/risk-evaluate" `
  -Method POST `
  -ContentType "application/json; charset=utf-8" `
  -Body $utf8Body

# Political
Invoke-RestMethod `
  -Uri "http://localhost:8000/ml/text/political" `
  -Method POST `
  -ContentType "application/json; charset=utf-8" `
  -Body $utf8Body

# Misinformation
Invoke-RestMethod `
  -Uri "http://localhost:8000/ml/text/misinformation" `
  -Method POST `
  -ContentType "application/json; charset=utf-8" `
  -Body $utf8Body

# Impersonation
Invoke-RestMethod `
  -Uri "http://localhost:8000/ml/text/impersonation" `
  -Method POST `
  -ContentType "application/json; charset=utf-8" `
  -Body $utf8Body

# AI Detection
Invoke-RestMethod `
  -Uri "http://localhost:8000/ml/text/ai-detection" `
  -Method POST `
  -ContentType "application/json; charset=utf-8" `
  -Body $utf8Body

# Defamation
Invoke-RestMethod `
  -Uri "http://localhost:8000/ml/text/defamation" `
  -Method POST `
  -ContentType "application/json; charset=utf-8" `
  -Body $utf8Body

# Named Entity Recognition
Invoke-RestMethod `
  -Uri "http://localhost:8000/ml/text/ner" `
  -Method POST `
  -ContentType "application/json; charset=utf-8" `
  -Body $utf8Body

# Explain
Invoke-RestMethod `
  -Uri "http://localhost:8000/ml/explain" `
  -Method POST `
  -ContentType "application/json; charset=utf-8" `
  -Body $utf8Body
