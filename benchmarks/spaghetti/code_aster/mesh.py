"""Mesh for this case: a straight line of beam cells."""
from rod import N
open("rod.mail", "w").write("TITRE\nrod\nFINSF\nCOOR_3D\n"+"".join(f"N{i+1} {i/N:.10g} 0. 0.\n" for i in range(N+1))+"FINSF\nSEG2\n"+"".join(f"M{i+1} N{i+1} N{i+2}\n" for i in range(N))+"FINSF\nGROUP_MA NOM=ROD\n"+"\n".join(" ".join(f"M{j+1}" for j in range(i, min(i+8, N))) for i in range(0, N, 8))+f"\nFINSF\nGROUP_NO NOM=TIP\nN1\nFINSF\nGROUP_NO NOM=HELD\nN{N+1}\nFINSF\nFIN\n")
