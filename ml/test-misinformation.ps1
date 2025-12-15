param(
  [string]$Text = "Texto de teste sobre fake news"
)

$body = @{
  text = $Text
  domain = "political"
} | ConvertTo-Json -Depth 5

$utf8Body = [System.Text.Encoding]::UTF8.GetBytes($body)

Invoke-RestMethod `
  -Uri "http://localhost:8001/ml/text/misinformation" `
  -Method POST `
  -ContentType "application/json; charset=utf-8" `
  -Body $utf8Body
