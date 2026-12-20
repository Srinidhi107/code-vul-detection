// =============================================================================
// Joern Scala Export Script: export_cpg.sc
// Compatible with Joern 4.x (Flatgraph) AND Joern 2.x/3.x (zero overflowdb imports).
//
// Exports one clean Graphviz DOT file per input C/C++ source file (<func_id>.c)
// containing AST, CFG, CDG, and (optionally) REACHING_DEF/DDG & CALL edges.
//
// Invoked by src/run_joern_pipeline.py:
//   joern --script joern/export_cpg.sc \
//         --param cpgFile=/path/to/cpg.bin \
//         --param outDir=/path/to/dots \
//         --param runDataflow=true \
//         --param maxNodes=1500
// =============================================================================

import java.io.{BufferedWriter, File, FileWriter}
import scala.collection.mutable
import io.shiftleft.codepropertygraph.generated.nodes.{AstNode, CallRepr, Declaration, FieldIdentifier, Method, StoredNode}
import io.shiftleft.semanticcpg.language._

private def escDot(s: Any): String = {
  if (s == null) return ""
  s.toString
    .replace("\\", "\\\\")
    .replace("\"", "\\\"")
    .replace("\r", " ")
    .replace("\n", "\\n")
    .replace("\t", " ")
}

private def nodeCode(n: StoredNode): String = n match {
  case a: AstNode => Option(a.code).getOrElse("")
  case _          => ""
}

private def nodeName(n: StoredNode): String = n match {
  case m: Method          => Option(m.name).getOrElse("")
  case c: CallRepr        => Option(c.name).getOrElse("")
  case d: Declaration     => Option(d.name).getOrElse("")
  case f: FieldIdentifier => Option(f.canonicalName).getOrElse("")
  case _                  => ""
}

private def nodeLine(n: StoredNode): String = n match {
  case a: AstNode => a.lineNumber.map(_.toString).getOrElse("")
  case _          => ""
}

private def funcIdFromFilename(path: String): String = {
  val base = new File(path).getName
  val idx = base.lastIndexOf('.')
  if (idx > 0) base.substring(0, idx) else base
}

@main def main(
  cpgFile: String,
  outDir: String,
  runDataflow: Boolean = true,
  maxNodes: Int = 1500
): Unit = {
  val outDirectory = new File(outDir)
  if (!outDirectory.exists()) outDirectory.mkdirs()

  importCpg(cpgFile)

  if (runDataflow) {
    try {
      run.ossdataflow
    } catch {
      case e: Throwable =>
        System.err.println(s"[WARN] ossdataflow skipped/failed on $cpgFile: ${e.getMessage}")
    }
  }

  // Group non-external user methods by source filename (<function_id>.c)
  val methodsByFile = cpg.method
    .filterNot(_.isExternal)
    .l
    .groupBy(m => Option(m.filename).getOrElse(""))
    .filter { case (fname, _) => fname.nonEmpty && fname != "<empty>" && fname != "<unknown>" }

  var exportedCount = 0

  methodsByFile.foreach { case (fname, methods) =>
    val funcId = funcIdFromFilename(fname)
    val nodesMap = mutable.LinkedHashMap[Long, StoredNode]()

    val candidateMethods = {
      val nonGlobal = methods.filterNot(m => m.name == "<global>" || m.name.startsWith("<clinit>"))
      if (nonGlobal.nonEmpty) nonGlobal else methods
    }

    val queue = mutable.Queue[StoredNode]()
    candidateMethods.foreach { m =>
      val mid = m.id()
      if (!nodesMap.contains(mid)) {
        nodesMap(mid) = m
        queue.enqueue(m)
      }
    }

    // BFS over typed Flatgraph AST edges, bounded by maxNodes
    while (queue.nonEmpty && nodesMap.size < maxNodes) {
      val cur = queue.dequeue()
      cur._astOut.foreach { dst =>
        val did = dst.id()
        if (!nodesMap.contains(did) && nodesMap.size < maxNodes) {
          nodesMap(did) = dst
          queue.enqueue(dst)
        }
      }
    }

    if (nodesMap.nonEmpty) {
      val dotFile = new File(outDirectory, s"$funcId.dot")
      val bw = new BufferedWriter(new FileWriter(dotFile))
      try {
        bw.write(s"""digraph "$funcId" {\n""")

        // Emit nodes with clean quoted attributes on a single line
        nodesMap.foreach { case (id, n) =>
          val nodeType = escDot(n.label())
          val codeRaw  = nodeCode(n)
          val codeTrim = if (codeRaw.length > 240) codeRaw.substring(0, 240) else codeRaw
          val code     = escDot(codeTrim)
          val name     = escDot(nodeName(n))
          val lineNo   = escDot(nodeLine(n))
          bw.write(
            s"""  "$id" [label="$nodeType" NODE_TYPE="$nodeType" CODE="$code" NAME="$name" LINE_NUMBER="$lineNo"];\n"""
          )
        }

        // Helper to emit intra-subgraph edges for a typed neighbor iterator
        val nodeIds = nodesMap.keySet
        def writeEdges(srcId: Long, targets: Iterator[StoredNode], edgeType: String): Unit = {
          targets.foreach { dst =>
            val dstId = dst.id()
            if (nodeIds.contains(dstId)) {
              bw.write(s"""  "$srcId" -> "$dstId" [label="$edgeType" EDGE_TYPE="$edgeType"];\n""")
            }
          }
        }

        // Emit AST, CFG, CDG, DDG (REACHING_DEF), and CALL/ARGUMENT/REF edges
        nodesMap.foreach { case (srcId, src) =>
          writeEdges(srcId, src._astOut, "AST")
          writeEdges(srcId, src._cfgOut, "CFG")
          writeEdges(srcId, src._cdgOut, "CDG")
          writeEdges(srcId, src._reachingDefOut, "DDG")
          writeEdges(srcId, src._callOut, "CALL")
          writeEdges(srcId, src._argumentOut, "CALL")
          writeEdges(srcId, src._refOut, "CALL")
        }

        bw.write("}\n")
        exportedCount += 1
      } finally {
        bw.close()
      }
    }
  }

  println(s"[OK] Exported $exportedCount DOT files to $outDir (runDataflow=$runDataflow)")
}
