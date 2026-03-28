const puppeteer = require('puppeteer');
(async () => {
  const browser = await puppeteer.launch();
  const page = await browser.newPage();
  page.on('console', msg => console.log('PAGE LOG:', msg.text()));
  page.on('pageerror', error => console.log('PAGE ERROR:', error.message));
  await page.goto('http://localhost:3001');
  
  // Wait a bit
  await new Promise(r => setTimeout(r, 2000));
  
  // Click open comment
  await page.click('#openCommentBtn');
  await new Promise(r => setTimeout(r, 1000));
  
  // Find singing tag and click
  const tags = await page.$$('.singing-tag');
  if (tags.length > 0) {
      console.log('Found singing tag, clicking...');
      await tags[0].click();
      await new Promise(r => setTimeout(r, 2000));
      console.log('Voice pocket opened. Check for react errors.');
  } else {
      console.log('No singing tag found');
  }
  
  await browser.close();
})();
